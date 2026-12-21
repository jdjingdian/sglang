"""Sealed hugepage memfd host allocator with a grantable memory contract.

The allocator backs SGLang HiCache host pools with 2 MiB or 1 GiB hugetlb
memfds.  Every memfd is sealed with ``F_SEAL_SHRINK|F_SEAL_GROW`` so a
consumer that attaches the fd to a zero-copy I/O daemon cannot truncate the
mapping and invalidate DMA targets.

This module is vendor-neutral: it imports no storage backend or accelerator
runtime.  Consumers receive descriptors through
``HostTensorAllocator.memory_regions()`` / ``HostKVCache.host_memory_regions()``.
"""

from __future__ import annotations

import ctypes
import dataclasses
import fcntl
import math
import mmap
import os

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.pool_host.common import HostTensorAllocator
from sglang.srt.mem_cache.pool_host.host_memory_grant import HostMemoryRegion
from sglang.srt.mem_cache.storage.mmap.mmap_allocator import (
    HUGEPAGE_BYTES_1GB,
    HUGEPAGE_BYTES_2MB,
    HUGEPAGE_MODE_OFF,
    hugepage_mode,
    hugepage_size_requested,
    hugetlb_pool_free_bytes,
    mmap_prefaulted,
    track_hugepage_tensor,
)

MFD_CLOEXEC = 0x0001
MFD_ALLOW_SEALING = 0x0002
MFD_HUGETLB = 0x0004
MFD_HUGE_2MB = 21 << 26
MFD_HUGE_1GB = 30 << 26
F_ADD_SEALS = 1033
F_SEAL_SHRINK = 0x0002
F_SEAL_GROW = 0x0004

_MFD_HUGE_FLAGS = {
    HUGEPAGE_BYTES_2MB: MFD_HUGE_2MB,
    HUGEPAGE_BYTES_1GB: MFD_HUGE_1GB,
}


@dataclasses.dataclass
class _SealedAllocation:
    fd: int
    mm: mmap.mmap
    array: object
    tensor: torch.Tensor
    host_ptr: int
    len_bytes: int


class SealedMemfdHugepageAllocator(HostTensorAllocator):
    """HostTensorAllocator backed by sealed hugetlb memfds.

    The allocator follows SGLang's ``SGLANG_HUGEPAGE_SIZE``/``MODE`` policy but
    intentionally fails closed instead of falling back to 4 KiB pages: a
    grantable host pool must keep the hugepage geometry its consumer validates.
    """

    name = "sealed_memfd"

    def __init__(self) -> None:
        super().__init__()
        self._allocations: list[_SealedAllocation] = []

    @classmethod
    def supports_hugetlb(cls) -> bool:
        return True

    @classmethod
    def free_hugetlb_bytes(cls) -> int:
        return hugetlb_pool_free_bytes()

    @property
    def fd(self):
        """Legacy single-region accessor; new consumers use memory_regions()."""
        return self._allocations[0].fd if self._allocations else None

    @property
    def mm(self):
        return self._allocations[0].mm if self._allocations else None

    @staticmethod
    def _hugepage_policy() -> tuple[int, int]:
        if not hasattr(os, "memfd_create"):
            raise RuntimeError(
                "sealed_memfd host allocator requires Linux memfd_create support"
            )
        if not all(hasattr(fcntl, name) for name in ("F_ADD_SEALS", "F_SEAL_SHRINK")):
            raise RuntimeError(
                "sealed_memfd host allocator requires fcntl memfd sealing support"
            )
        size = hugepage_size_requested()
        if size not in _MFD_HUGE_FLAGS:
            raise ValueError(
                "sealed_memfd host allocator requires SGLANG_HUGEPAGE_SIZE=2MB or "
                f"1GB; got {envs.SGLANG_HUGEPAGE_SIZE.get()!r}"
            )
        if hugepage_mode(size) == HUGEPAGE_MODE_OFF:
            raise ValueError(
                "sealed_memfd host allocator requires hugepages enabled; "
                "SGLANG_HUGEPAGE_MODE=off"
            )
        return size, _MFD_HUGE_FLAGS[size]

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        if device != "cpu":
            raise ValueError(
                "SealedMemfdHugepageAllocator only supports CPU allocations; "
                f"got {device!r}"
            )
        self.dtype = dtype
        self.dims = dims
        numel = math.prod(dims)
        if numel == 0:
            return torch.empty(dims, dtype=dtype, device=device)
        nbytes = numel * torch.empty((), dtype=dtype).element_size()
        hugepage_size, hugepage_flag = self._hugepage_policy()
        alloc_bytes = (nbytes + hugepage_size - 1) // hugepage_size * hugepage_size
        flags = (
            MFD_CLOEXEC
            | MFD_ALLOW_SEALING
            | MFD_HUGETLB
            | hugepage_flag
        )
        try:
            fd = os.memfd_create("sglang_host_grant", flags)
        except OSError as error:
            raise RuntimeError(
                "sealed_memfd could not create a hugetlb memfd "
                f"(SGLANG_HUGEPAGE_SIZE={envs.SGLANG_HUGEPAGE_SIZE.get()!r}, "
                f"alloc_bytes={alloc_bytes}): {error}"
            ) from error
        mm = None
        try:
            os.ftruncate(fd, alloc_bytes)
            fcntl.fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW)
            mm = mmap_prefaulted(fd, alloc_bytes, mmap.MAP_SHARED)
            host_ptr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
            if host_ptr % hugepage_size != 0:
                raise RuntimeError(
                    f"sealed_memfd mapping {host_ptr:#x} is not aligned to "
                    f"hugepage size {hugepage_size}"
                )
            array = (ctypes.c_uint8 * nbytes).from_address(host_ptr)
            tensor = torch.frombuffer(array, dtype=dtype, count=numel).reshape(dims)
            track_hugepage_tensor(tensor)
        except BaseException:
            if mm is not None:
                try:
                    mm.close()
                except (BufferError, OSError, ValueError):
                    pass
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        self._allocations.append(
            _SealedAllocation(
                fd=fd,
                mm=mm,
                array=array,
                tensor=tensor,
                host_ptr=host_ptr,
                len_bytes=alloc_bytes,
            )
        )
        return tensor

    def memory_regions(self) -> tuple[HostMemoryRegion, ...]:
        return tuple(
            HostMemoryRegion(
                fd=allocation.fd,
                host_ptr=allocation.host_ptr,
                len_bytes=allocation.len_bytes,
                offset_bytes=0,
            )
            for allocation in self._allocations
        )

    def release(self) -> None:
        """Unmap allocations and close their memfds (idempotent)."""
        allocations = getattr(self, "_allocations", None)
        if not allocations:
            self._allocations = []
            return
        self._allocations = []
        for allocation in allocations:
            # Drop Python buffer exports before closing the mmap.
            allocation.array = None
            allocation.tensor = None
            try:
                allocation.mm.close()
            except (BufferError, OSError, ValueError):
                pass
            try:
                os.close(allocation.fd)
            except OSError:
                pass

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass
