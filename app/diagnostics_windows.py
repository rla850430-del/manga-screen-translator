"""Windows probes used by the diagnostic session."""
import ctypes
import json
import subprocess
from ctypes import wintypes


def snapshot_modules():
    """Return module basenames and the number of failed observations."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    current = kernel.GetCurrentProcess
    current.argtypes = []
    current.restype = wintypes.HANDLE
    enumerate_modules = kernel.K32EnumProcessModulesEx
    enumerate_modules.argtypes = (
        wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE), wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), wintypes.DWORD,
    )
    enumerate_modules.restype = wintypes.BOOL
    get_name = kernel.K32GetModuleBaseNameW
    get_name.argtypes = (wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD)
    get_name.restype = wintypes.DWORD
    process = current()
    capacity = 256
    for _ in range(4):
        modules = (wintypes.HMODULE * capacity)()
        needed = wintypes.DWORD()
        size = ctypes.sizeof(modules)
        if not enumerate_modules(process, modules, size, ctypes.byref(needed), 3):
            raise ctypes.WinError(ctypes.get_last_error())
        capacity = needed.value // ctypes.sizeof(wintypes.HMODULE)
        if needed.value <= size:
            break
    else:
        return [], 1

    names = set()
    failures = 0
    buffer = ctypes.create_unicode_buffer(1024)
    for module in modules[:capacity]:
        length = get_name(process, module, buffer, len(buffer))
        if 0 < length < len(buffer) - 1:
            names.add(buffer.value.lower())
        else:
            failures += 1
    return sorted(names), failures


def query_gpu_drivers():
    """Query adapter names and raw Windows driver versions off the GUI thread."""
    command = (
        "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "
        "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion "
        "| ConvertTo-Json -Compress"
    )
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True, check=True, timeout=5, encoding="utf-8",
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        adapters = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError, AttributeError):
        return []
    if isinstance(adapters, dict):
        adapters = [adapters]
    return [
        {"name": adapter["Name"], "driver_version": adapter["DriverVersion"],
         "source": "Win32_VideoController"}
        for adapter in adapters or []
        if isinstance(adapter.get("Name"), str) and isinstance(adapter.get("DriverVersion"), str)
    ]
