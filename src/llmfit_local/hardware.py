from dataclasses import dataclass
import ctypes
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path


@dataclass
class HardwareProfile:
    os_name: str
    arch: str
    cpu_cores: int
    ram_gb: float
    gpu_name: str | None
    vram_gb: float
    unified_memory: bool
    free_disk_gb: float


def _detect_ram_gb() -> float:
    system = platform.system()
    if system == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(stat.ullTotalPhys / (1024**3), 2)

    if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and phys_pages > 0:
            return round((page_size * phys_pages) / (1024**3), 2)

    return 8.0


def _detect_nvidia_gpu() -> tuple[str | None, float]:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None, 0.0

    if not output:
        return None, 0.0

    names: list[str] = []
    total_mib = 0.0
    for line in output.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            names.append(parts[0])
            try:
                total_mib += float(parts[1])
            except ValueError:
                pass

    if not names:
        return None, 0.0

    display_name = names[0] if len(names) == 1 else f"{len(names)}x {names[0]}"
    return display_name, round(total_mib / 1024.0, 2)


def _detect_amd_rocm_gpu() -> tuple[str | None, float]:
    try:
        output = subprocess.check_output(
            ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        data = json.loads(output)
    except (FileNotFoundError, subprocess.SubprocessError, OSError, json.JSONDecodeError):
        return None, 0.0

    total_bytes = 0
    gpu_name: str | None = None
    for card_info in data.values():
        if not isinstance(card_info, dict):
            continue
        if gpu_name is None:
            gpu_name = card_info.get("Card Series") or card_info.get("Card Model")
        vram_raw = card_info.get("VRAM Total Memory (B)")
        if vram_raw is not None:
            try:
                total_bytes += int(vram_raw)
            except ValueError:
                pass

    if total_bytes > 0:
        return gpu_name or "AMD ROCm GPU", round(total_bytes / (1024**3), 2)
    return None, 0.0


def _detect_windows_discrete_gpu() -> tuple[str | None, float]:
    if platform.system() != "Windows":
        return None, 0.0
    ps_cmd = (
        "Get-CimInstance Win32_VideoController | "
        "Where-Object { $_.AdapterRAM -gt 1073741824 } | "
        "Select-Object Name,AdapterRAM | ConvertTo-Json -Compress"
    )
    try:
        output = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=4,
        ).strip()
        if not output:
            return None, 0.0
        parsed = json.loads(output)
        items = parsed if isinstance(parsed, list) else [parsed]
    except (FileNotFoundError, subprocess.SubprocessError, OSError, json.JSONDecodeError):
        return None, 0.0

    best_name: str | None = None
    best_vram = 0.0
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name", "")).strip()
        ram_bytes = item.get("AdapterRAM") or 0
        try:
            vram_gb = round(float(ram_bytes) / (1024**3), 2)
        except (TypeError, ValueError):
            continue
        if vram_gb > best_vram and "Microsoft Basic" not in name:
            best_vram = vram_gb
            best_name = name or "Discrete GPU"

    return best_name, best_vram


def detect_hardware(
    ram_override_gb: float | None = None,
    vram_override_gb: float | None = None,
) -> HardwareProfile:
    os_name = platform.system()
    arch = platform.machine()
    cpu_cores = os.cpu_count() or 1
    ram_gb = ram_override_gb if ram_override_gb is not None else _detect_ram_gb()

    gpu_name, detected_vram = _detect_nvidia_gpu()
    if gpu_name is None:
        gpu_name, detected_vram = _detect_amd_rocm_gpu()
    if gpu_name is None and os_name == "Windows":
        gpu_name, detected_vram = _detect_windows_discrete_gpu()

    unified_memory = False
    if vram_override_gb is not None:
        vram_gb = vram_override_gb
        if gpu_name is None and vram_gb > 0:
            gpu_name = "Custom GPU"
    elif gpu_name is not None:
        vram_gb = detected_vram
    elif os_name == "Darwin" and arch.lower() in {"arm64", "aarch64"}:
        unified_memory = True
        gpu_name = "Apple Silicon Unified GPU"
        vram_gb = round(ram_gb * 0.75, 2)
    else:
        vram_gb = 0.0

    free_bytes = shutil.disk_usage(Path.home()).free
    free_disk_gb = round(free_bytes / (1024**3), 1)

    return HardwareProfile(
        os_name=os_name,
        arch=arch,
        cpu_cores=cpu_cores,
        ram_gb=ram_gb,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        unified_memory=unified_memory,
        free_disk_gb=free_disk_gb,
    )
