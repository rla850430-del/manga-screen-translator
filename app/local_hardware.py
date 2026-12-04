from __future__ import annotations

import ctypes as c
import re
import subprocess
from collections.abc import Iterator
from ctypes import wintypes as w
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from uuid import UUID


class MemoryStatus(c.Structure):
    _fields_ = [
        ("length", w.DWORD), ("load", w.DWORD), ("physical", c.c_ulonglong),
        ("available", c.c_ulonglong), ("values", c.c_ulonglong * 5),
    ]


class AdapterDescription(c.Structure):
    _fields_ = [
        ("name", w.WCHAR * 128), ("ids", w.UINT * 4), ("dedicated", c.c_size_t),
        ("dedicated_system", c.c_size_t), ("shared", c.c_size_t), ("luid", w.DWORD * 2),
        ("flags", w.UINT),
    ]


def _method(pointer: c.c_void_p, index: int, result, *arguments):
    table = c.cast(pointer, c.POINTER(c.POINTER(c.c_void_p))).contents
    return c.WINFUNCTYPE(result, c.c_void_p, *arguments)(table[index])


def _dedicated_memory() -> Iterator[tuple[str, int]]:
    factory = c.c_void_p()
    guid = (c.c_ubyte * 16).from_buffer_copy(UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le)
    create = c.windll.dxgi.CreateDXGIFactory1
    create.argtypes = [c.c_void_p, c.POINTER(c.c_void_p)]
    if create(guid, c.byref(factory)) != 0:
        return
    try:
        enum = _method(factory, 12, c.c_long, w.UINT, c.POINTER(c.c_void_p))
        for index in range(32):
            adapter = c.c_void_p()
            if enum(factory, index, c.byref(adapter)) != 0:
                break
            try:
                desc = AdapterDescription()
                describe = _method(adapter, 10, c.c_long, c.POINTER(AdapterDescription))
                if describe(adapter, c.byref(desc)) == 0:
                    yield desc.name, desc.dedicated
            finally:
                _method(adapter, 2, w.ULONG)(adapter)
    finally:
        _method(factory, 2, w.ULONG)(factory)


def _name_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower().replace("(tm)", "").replace("(r)", ""))


@dataclass(frozen=True)
class GpuDevice:
    id: str
    name: str
    dedicated_gib: float


@dataclass(frozen=True)
class HardwareProfile:
    ram_gib: float
    gpu: GpuDevice | None


@lru_cache(maxsize=4)
def hardware_profile(vulkan_binary: Path) -> HardwareProfile:
    memory = MemoryStatus()
    memory.length = c.sizeof(memory)
    ram = memory.physical / (1024 ** 3) if c.windll.kernel32.GlobalMemoryStatusEx(c.byref(memory)) else 0
    if not vulkan_binary.is_file():
        return HardwareProfile(ram, None)

    try:
        dedicated = {_name_key(name): size for name, size in _dedicated_memory()}
        result = subprocess.run(
            [str(vulkan_binary), "--list-devices"], cwd=vulkan_binary.parent,
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=4,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return HardwareProfile(ram, None)

    devices = []
    for device_id, name, reported in re.findall(r"^\s*((?:Vulkan|ROCm|HIP)\d+): (.+?) \((\d+) MiB, \d+ MiB free\)", result.stdout, re.M):
        size = dedicated.get(_name_key(name), 0) / (1024 ** 3)
        if device_id.startswith(("ROCm", "HIP")) and size < 2:
            size = min(int(reported) / 1024, ram / 2)
        if size >= 2:
            devices.append(GpuDevice(device_id, name, size))
    gpu = max(devices, key=lambda device: device.dedicated_gib, default=None)
    return HardwareProfile(ram, gpu)
