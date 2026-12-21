"""Generic descriptor for host-pool memory attachable by zero-copy consumers.

A storage backend loaded out-of-tree can attach a host pool as a grant only
when it receives the backing file descriptor and the address/length window that
corresponds to SGLang's mapping.  This module keeps that contract independent
of any storage backend, accelerator runtime, or allocator implementation.

Ownership rules:
- SGLang owns the allocator's fds and mappings for the lifetime of the host
  pool.  A consumer must duplicate or borrow the fd and must never close the
  fd it receives here.
- ``release_host_allocator()`` is called by the pool teardown path after the
  pool's buffers have been unregistered.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class HostMemoryRegion:
    """One contiguous host mapping exposed to a zero-copy grant consumer.

    Attributes:
        fd: Owning process file descriptor. The consumer must not close it.
        host_ptr: Host virtual address of the start of the mapping.
        len_bytes: Length of the mapping in bytes; must be positive.
        offset_bytes: Byte offset inside ``fd`` corresponding to ``host_ptr``.
    """

    fd: int
    host_ptr: int
    len_bytes: int
    offset_bytes: int = 0

    def __post_init__(self) -> None:
        for name in ("fd", "host_ptr", "len_bytes", "offset_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"HostMemoryRegion.{name} must be an int, got {type(value).__name__}"
                )
        if self.fd < 0:
            raise ValueError(f"HostMemoryRegion.fd must be non-negative, got {self.fd}")
        if self.host_ptr < 0:
            raise ValueError(
                f"HostMemoryRegion.host_ptr must be non-negative, got {self.host_ptr}"
            )
        if self.len_bytes <= 0:
            raise ValueError(
                f"HostMemoryRegion.len_bytes must be positive, got {self.len_bytes}"
            )
        if self.offset_bytes < 0:
            raise ValueError(
                "HostMemoryRegion.offset_bytes must be non-negative, "
                f"got {self.offset_bytes}"
            )

    def to_dict(self) -> dict[str, int]:
        return {
            "fd": self.fd,
            "host_ptr": self.host_ptr,
            "len_bytes": self.len_bytes,
            "offset_bytes": self.offset_bytes,
        }


def allocator_memory_regions(allocator: Any) -> tuple[HostMemoryRegion, ...]:
    """Return validated grant regions from an allocator, if it exposes any.

    Allocators that do not implement the optional ``memory_regions()`` hook
    (including third-party allocators written before this contract) report no
    regions instead of failing pool creation.
    """

    if allocator is None:
        return ()
    getter = getattr(allocator, "memory_regions", None)
    if not callable(getter):
        return ()
    raw = getter()
    if raw is None:
        return ()
    if isinstance(raw, HostMemoryRegion):
        regions: Iterable[HostMemoryRegion] = (raw,)
    else:
        regions = tuple(raw)
    result = tuple(regions)
    for region in result:
        if not isinstance(region, HostMemoryRegion):
            raise TypeError(
                "allocator.memory_regions() must return HostMemoryRegion objects; "
                f"got {type(region).__name__}"
            )
    return result


def release_host_allocator(allocator: Any) -> None:
    """Run an allocator's optional idempotent release hook."""

    if allocator is None:
        return
    release = getattr(allocator, "release", None)
    if callable(release):
        release()
