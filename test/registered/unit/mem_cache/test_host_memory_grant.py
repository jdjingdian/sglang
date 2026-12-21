from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import fcntl
import json
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.pool_host import common as host_common
from sglang.srt.mem_cache.pool_host import sealed_memfd as sealed_module
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.mem_cache.pool_host.common import (
    HostTensorAllocator,
    ShmHostTensorAllocator,
    get_allocator_class_from_storage,
    get_allocator_from_storage,
    get_allocator_type,
    register_host_allocator,
)
from sglang.srt.mem_cache.pool_host.host_memory_grant import (
    HostMemoryRegion,
    allocator_memory_regions,
    release_host_allocator,
)
from sglang.srt.mem_cache.pool_host.sealed_memfd import SealedMemfdHugepageAllocator
from sglang.srt.mem_cache.storage.mmap import tensor_uses_hugepage

F_GET_SEALS = 1034
F_SEAL_SHRINK = 0x0002
F_SEAL_GROW = 0x0004


class _DummyPool:
    pool_label = "kv"

    def __init__(self, allocator):
        self.allocator = allocator

    host_memory_regions = HostKVCache.host_memory_regions
    host_grant_info = HostKVCache.host_grant_info


class _FakeAllocator(HostTensorAllocator):
    def __init__(self, regions=()):
        super().__init__()
        self._regions = tuple(regions)
        self.release_calls = 0

    def memory_regions(self):
        return self._regions

    def release(self):
        self.release_calls += 1


class TestHostMemoryRegion(unittest.TestCase):
    def test_valid_region_and_to_dict(self):
        region = HostMemoryRegion(
            fd=3, host_ptr=0x10000, len_bytes=4096, offset_bytes=4096
        )
        self.assertEqual(
            region.to_dict(),
            {
                "fd": 3,
                "host_ptr": 0x10000,
                "len_bytes": 4096,
                "offset_bytes": 4096,
            },
        )
        self.assertEqual(HostMemoryRegion(fd=3, host_ptr=0, len_bytes=1).offset_bytes, 0)

    def test_invalid_region_fields_fail_closed(self):
        cases = [
            ({"fd": True, "host_ptr": 0, "len_bytes": 1}, TypeError),
            ({"fd": -1, "host_ptr": 0, "len_bytes": 1}, ValueError),
            ({"fd": 3, "host_ptr": -1, "len_bytes": 1}, ValueError),
            ({"fd": 3, "host_ptr": 0, "len_bytes": 0}, ValueError),
            ({"fd": 3, "host_ptr": 0, "len_bytes": 1, "offset_bytes": -1}, ValueError),
            (
                {"fd": 3, "host_ptr": 0, "len_bytes": 1, "offset_bytes": False},
                TypeError,
            ),
        ]
        for kwargs, exc in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(exc):
                    HostMemoryRegion(**kwargs)

    def test_allocator_region_helpers(self):
        self.assertEqual(allocator_memory_regions(None), ())
        self.assertEqual(allocator_memory_regions(object()), ())

        region = HostMemoryRegion(fd=3, host_ptr=0x1000, len_bytes=4096)

        class LegacyAllocator:
            def memory_regions(self):
                return None

        self.assertEqual(allocator_memory_regions(LegacyAllocator()), ())

        class OneRegionAllocator:
            def memory_regions(self):
                return region

        self.assertEqual(allocator_memory_regions(OneRegionAllocator()), (region,))

        class BadAllocator:
            def memory_regions(self):
                return [{"fd": 3}]

        with self.assertRaises(TypeError):
            allocator_memory_regions(BadAllocator())

        allocator = _FakeAllocator([region])
        self.assertEqual(allocator_memory_regions(allocator), (region,))
        release_host_allocator(allocator)
        release_host_allocator(allocator)
        self.assertEqual(allocator.release_calls, 2)
        release_host_allocator(None)


class TestHostKVCacheContract(unittest.TestCase):
    def test_host_memory_regions_and_legacy_grant_info(self):
        region = HostMemoryRegion(fd=3, host_ptr=0x1000, len_bytes=4096)
        pool = _DummyPool(_FakeAllocator([region]))
        self.assertEqual(pool.host_memory_regions(), (region,))
        self.assertIs(pool.host_grant_info(), region)

        empty = _DummyPool(_FakeAllocator())
        self.assertEqual(empty.host_memory_regions(), ())
        self.assertIsNone(empty.host_grant_info())

        two = _DummyPool(
            _FakeAllocator(
                [
                    region,
                    HostMemoryRegion(fd=4, host_ptr=0x2000, len_bytes=4096),
                ]
            )
        )
        self.assertEqual(len(two.host_memory_regions()), 2)
        with self.assertRaisesRegex(RuntimeError, "use host_memory_regions"):
            two.host_grant_info()

    def test_destroy_releases_allocator_once(self):
        allocator = _FakeAllocator()
        pool = SimpleNamespace(
            _destroyed=False,
            allocator=allocator,
            kv_buffer=None,
            pin_memory=False,
        )
        HostKVCache.destroy(pool)
        self.assertEqual(allocator.release_calls, 1)
        HostKVCache.destroy(pool)
        self.assertEqual(allocator.release_calls, 1)

    def test_real_host_pool_exposes_regions_and_releases_on_destroy(self):
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost

        with envs.SGLANG_HUGEPAGE_SIZE.override(""):
            device_pool = MHATokenToKVPool(
                size=4,
                page_size=2,
                dtype=torch.float16,
                head_num=2,
                head_dim=4,
                layer_num=2,
                device="cpu",
                enable_memory_saver=False,
            )
            host_pool = MHATokenToKVPoolHost(
                buffer_info=device_pool.get_device_pool_infos()[0].buffer_info,
                host_to_device_ratio=2.0,
                host_size=0,
                page_size=2,
                layout="layer_first",
                pin_memory=False,
                device="cpu",
                allocator_type="shm",
                device_capacity_tokens=device_pool.size,
                start_layer=device_pool.start_layer,
                end_layer=device_pool.end_layer,
                write_back_staging=device_pool.hicache_write_back_staging,
            )
            regions = host_pool.host_memory_regions()
            self.assertEqual(len(regions), 1)
            self.assertEqual(host_pool.host_grant_info(), regions[0])
            fd = regions[0].fd
            host_pool.destroy()
            self.assertEqual(host_pool.host_memory_regions(), ())
            with self.assertRaises(OSError):
                os.fstat(fd)


class TestShmHostTensorAllocatorContract(unittest.TestCase):
    def test_multi_allocation_regions_and_release(self):
        allocator = ShmHostTensorAllocator()
        first = allocator.allocate((1024,), torch.float32, "cpu")
        second = allocator.allocate((2048,), torch.float32, "cpu")
        regions = allocator.memory_regions()
        self.assertEqual(len(regions), 2)
        self.assertEqual(regions[0].host_ptr, first.data_ptr())
        self.assertEqual(regions[1].host_ptr, second.data_ptr())
        self.assertEqual(regions[0].offset_bytes, 0)
        self.assertGreaterEqual(regions[0].len_bytes, first.nbytes)
        self.assertGreaterEqual(regions[1].len_bytes, second.nbytes)
        self.assertEqual(allocator.fd, regions[0].fd)
        self.assertEqual(regions[0].fd, allocator.fds[0])
        self.assertEqual(os.fstat(regions[0].fd).st_size, regions[0].len_bytes)

        fds = [region.fd for region in regions]
        allocator.release()
        self.assertEqual(allocator.memory_regions(), ())
        self.assertIsNone(allocator.fd)
        for fd in fds:
            with self.assertRaises(OSError):
                os.fstat(fd)
        allocator.release()


class TestSealedMemfdAllocator(unittest.TestCase):
    def _fake_memory(self, backend="dynamic", extra_config=None):
        return SimpleNamespace(
            hicache_storage_backend=backend,
            hicache_storage_backend_extra_config=extra_config,
        )

    def test_requires_configured_hugepages(self):
        allocator = SealedMemfdHugepageAllocator()
        with (
            envs.SGLANG_HUGEPAGE_SIZE.override(""),
            envs.SGLANG_HUGEPAGE_MODE.override("prefer"),
        ):
            with self.assertRaisesRegex(ValueError, "SGLANG_HUGEPAGE_SIZE"):
                allocator.allocate((16,), torch.float32, "cpu")
        with (
            envs.SGLANG_HUGEPAGE_SIZE.override("2MB"),
            envs.SGLANG_HUGEPAGE_MODE.override("off"),
        ):
            with self.assertRaisesRegex(ValueError, "hugepages enabled"):
                allocator.allocate((16,), torch.float32, "cpu")
        with self.assertRaisesRegex(ValueError, "CPU allocations"):
            with (
                envs.SGLANG_HUGEPAGE_SIZE.override("2MB"),
                envs.SGLANG_HUGEPAGE_MODE.override("required"),
            ):
                allocator.allocate((16,), torch.float32, "cuda")

    @unittest.skipUnless(hasattr(os, "memfd_create"), "requires Linux memfd_create")
    def test_memfd_creation_failure_is_fatal(self):
        allocator = SealedMemfdHugepageAllocator()
        with (
            envs.SGLANG_HUGEPAGE_SIZE.override("2MB"),
            envs.SGLANG_HUGEPAGE_MODE.override("required"),
            mock.patch.object(
                sealed_module.os, "memfd_create", side_effect=OSError(12, "ENOMEM")
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "could not create a hugetlb memfd"):
                allocator.allocate((16,), torch.float32, "cpu")

    def _free_2mb_hugepages(self):
        path = "/sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages"
        try:
            with open(path) as handle:
                return int(handle.read().strip())
        except (OSError, ValueError):
            return 0

    @unittest.skipUnless(
        hasattr(os, "memfd_create") and os.name == "posix",
        "requires Linux memfd_create",
    )
    def test_hugepage_allocation_contract_when_available(self):
        if self._free_2mb_hugepages() < 2:
            self.skipTest("requires at least two free 2 MiB hugepages")
        with (
            envs.SGLANG_HUGEPAGE_SIZE.override("2MB"),
            envs.SGLANG_HUGEPAGE_MODE.override("required"),
        ):
            allocator = SealedMemfdHugepageAllocator()
            first = allocator.allocate((1024,), torch.float32, "cpu")
            second = allocator.allocate((2048,), torch.float32, "cpu")
            regions = allocator.memory_regions()
            self.assertEqual(len(regions), 2)
            self.assertEqual(regions[0].host_ptr, first.data_ptr())
            self.assertEqual(regions[1].host_ptr, second.data_ptr())
            for region, tensor in zip(regions, (first, second), strict=True):
                self.assertEqual(region.host_ptr % (2 * 1024**2), 0)
                self.assertEqual(region.len_bytes % (2 * 1024**2), 0)
                self.assertGreaterEqual(region.len_bytes, tensor.nbytes)
                self.assertEqual(region.offset_bytes, 0)
                self.assertTrue(tensor_uses_hugepage(tensor))
                seals = fcntl.fcntl(region.fd, F_GET_SEALS)
                self.assertEqual(seals & (F_SEAL_SHRINK | F_SEAL_GROW), F_SEAL_SHRINK | F_SEAL_GROW)
            self.assertEqual(allocator.fd, regions[0].fd)
            self.assertIs(allocator.mm, allocator._allocations[0].mm)
            fds = [region.fd for region in regions]
            allocator.release()
            self.assertEqual(allocator.memory_regions(), ())
            for fd in fds:
                with self.assertRaises(OSError):
                    os.fstat(fd)
            allocator.release()


class TestAllocatorSelection(unittest.TestCase):
    def _assert_selected(self, backend, extra_config, expected):
        with mock.patch.object(
            host_common, "get_memory", return_value=SimpleNamespace(
                hicache_storage_backend=backend,
                hicache_storage_backend_extra_config=extra_config,
            )
        ):
            self.assertEqual(get_allocator_type(), expected)

    def test_selected_allocator_types(self):
        self._assert_selected("dynamic", json.dumps({"allocator": "shm"}), "shm")
        self._assert_selected(
            "dynamic", json.dumps({"allocator": "sealed_memfd"}), "sealed_memfd"
        )
        self._assert_selected("dynamic", json.dumps({"pools": {}}), "dynamic")
        self._assert_selected("shm", None, "shm")
        self._assert_selected("file", None, "file")
        self._assert_selected("dynamic", None, "dynamic")

    def test_builtin_resolution(self):
        self.assertIs(
            get_allocator_class_from_storage("sealed_memfd"), SealedMemfdHugepageAllocator
        )
        self.assertIsInstance(
            get_allocator_from_storage("sealed_memfd"), SealedMemfdHugepageAllocator
        )
        self.assertIs(
            get_allocator_class_from_storage("shm"), ShmHostTensorAllocator
        )

    def test_plugin_config_resolution(self):
        plugin = {
            "module_path": "sglang.srt.mem_cache.pool_host.sealed_memfd",
            "class_name": "SealedMemfdHugepageAllocator",
        }
        with mock.patch.object(
            host_common,
            "get_memory",
            return_value=SimpleNamespace(
                hicache_storage_backend="dynamic",
                hicache_storage_backend_extra_config=json.dumps(
                    {"allocator": plugin}
                ),
            ),
        ):
            allocator_type = get_allocator_type()
        self.assertTrue(allocator_type.startswith("plugin:"))
        self.assertIs(
            get_allocator_class_from_storage(allocator_type),
            SealedMemfdHugepageAllocator,
        )
        with self.assertRaisesRegex(ValueError, "class_name"):
            host_common._allocator_type_from_config(
                {"module_path": "x", "class_name": "bad-class"}
            )
        with self.assertRaisesRegex(ValueError, "module_path"):
            host_common._allocator_type_from_config(
                {"module_path": "bad:module", "class_name": "Z"}
            )
        with self.assertRaisesRegex(ValueError, "unknown keys"):
            host_common._allocator_type_from_config(
                {"module_path": "x.y", "class_name": "Z", "extra": 1}
            )

    def test_invalid_explicit_allocator_fails_closed(self):
        with mock.patch.object(
            host_common,
            "get_memory",
            return_value=SimpleNamespace(
                hicache_storage_backend="dynamic",
                hicache_storage_backend_extra_config=json.dumps(
                    {"allocator": "not_an_allocator"}
                ),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "unknown HiCache host allocator"):
                get_allocator_type()

    def test_registered_allocator_and_duplicate_validation(self):
        name = "test_registered_host_allocator"
        try:
            register_host_allocator(name, _FakeAllocator)
            with self.assertRaisesRegex(ValueError, "already registered"):
                register_host_allocator(name, _FakeAllocator)
            register_host_allocator(name, _FakeAllocator, replace=True)
            with mock.patch.object(
                host_common,
                "get_memory",
                return_value=SimpleNamespace(
                    hicache_storage_backend="dynamic",
                    hicache_storage_backend_extra_config=json.dumps(
                        {"allocator": name}
                    ),
                ),
            ):
                self.assertEqual(get_allocator_type(), name)
            self.assertIs(
                get_allocator_class_from_storage(name), _FakeAllocator
            )
            self.assertIsInstance(get_allocator_from_storage(name), _FakeAllocator)
            with self.assertRaisesRegex(ValueError, "reserved"):
                register_host_allocator("shm", _FakeAllocator)
            with self.assertRaisesRegex(ValueError, "without ':'"):
                register_host_allocator("bad:name", _FakeAllocator)
        finally:
            host_common._HOST_ALLOCATOR_RESOLVERS.pop(name, None)


if __name__ == "__main__":
    unittest.main()
