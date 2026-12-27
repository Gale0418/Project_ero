"""System RAM and NVIDIA GPU VRAM monitoring + resource admission gate."""

from __future__ import annotations

import csv
import ctypes
from dataclasses import dataclass
import os
import subprocess
import threading
import time
from typing import Any

NORMAL_PRIORITY_CLASS = 0x00000020
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
PROCESS_SET_INFORMATION = 0x0200
_low_priority_enabled: bool = False


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


@dataclass(frozen=True)
class ResourceSnapshot:
    ram_total_gb: float
    ram_avail_gb: float
    ram_used_pct: float
    gpu_name: str | None = None
    vram_used_mb: int | None = None
    vram_total_mb: int | None = None
    gpu_util_pct: int | None = None
    gpu_temp_c: int | None = None
    gpu_power_w: float | None = None
    gpu_power_limit_w: float | None = None
    gpu_fan_pct: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ram_total_gb": round(self.ram_total_gb, 2),
            "ram_avail_gb": round(self.ram_avail_gb, 2),
            "ram_used_pct": round(self.ram_used_pct, 1),
            "gpu_name": self.gpu_name,
            "vram_used_mb": self.vram_used_mb,
            "vram_total_mb": self.vram_total_mb,
            "gpu_util_pct": self.gpu_util_pct,
            "gpu_temp_c": self.gpu_temp_c,
            "gpu_power_w": round(self.gpu_power_w, 1) if self.gpu_power_w is not None else None,
            "gpu_power_limit_w": round(self.gpu_power_limit_w, 1) if self.gpu_power_limit_w is not None else None,
            "gpu_fan_pct": self.gpu_fan_pct,
        }


def _parse_int_opt(val: str | None) -> int | None:
    if not val or "n/a" in val.lower():
        return None
    try:
        return int(float(val.strip()))
    except (ValueError, TypeError):
        return None


def _parse_float_opt(val: str | None) -> float | None:
    if not val or "n/a" in val.lower():
        return None
    try:
        return float(val.strip())
    except (ValueError, TypeError):
        return None


_gpu_cache: tuple[float, dict[str, Any]] = (0.0, {})
_GPU_CACHE_TTL_SEC = 2.5
_gpu_cache_lock = threading.Lock()


def read_system_ram() -> tuple[float, float, float]:
    """Return (total_gb, avail_gb, used_pct) via Windows GlobalMemoryStatusEx."""
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    kernel32 = getattr(ctypes, "windll", None)
    if kernel32 is None:
        return 32.0, 16.0, 50.0
    if not kernel32.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return 0.0, 0.0, 100.0
    gb = 1024.0 ** 3
    total_gb = status.ullTotalPhys / gb
    avail_gb = status.ullAvailPhys / gb
    used_pct = float(status.dwMemoryLoad)
    return total_gb, avail_gb, used_pct


def read_nvidia_gpu(force: bool = False) -> dict[str, Any]:
    """Query nvidia-smi for VRAM, utilization, temperature, power & fan with short TTL cache."""
    global _gpu_cache
    with _gpu_cache_lock:
        now = time.monotonic()
        if not force and _gpu_cache[1] and (now - _gpu_cache[0]) < _GPU_CACHE_TTL_SEC:
            return dict(_gpu_cache[1])

        result: dict[str, Any] = {
            "gpu_name": None,
            "vram_used_mb": None,
            "vram_total_mb": None,
            "gpu_util_pct": None,
            "gpu_temp_c": None,
            "gpu_power_w": None,
            "gpu_power_limit_w": None,
            "gpu_fan_pct": None,
        }
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit,fan.speed",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=2.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.returncode == 0 and proc.stdout.strip():
                line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    result["gpu_name"] = parts[0] or None
                    result["vram_used_mb"] = _parse_int_opt(parts[1])
                    result["vram_total_mb"] = _parse_int_opt(parts[2])
                    result["gpu_util_pct"] = _parse_int_opt(parts[3])
                if len(parts) >= 5:
                    result["gpu_temp_c"] = _parse_int_opt(parts[4])
                if len(parts) >= 6:
                    result["gpu_power_w"] = _parse_float_opt(parts[5])
                if len(parts) >= 7:
                    result["gpu_power_limit_w"] = _parse_float_opt(parts[6])
                if len(parts) >= 8:
                    result["gpu_fan_pct"] = _parse_int_opt(parts[7])
        except Exception:
            pass

        _gpu_cache = (time.monotonic(), dict(result))
        return result


def get_resource_snapshot() -> ResourceSnapshot:
    total_gb, avail_gb, used_pct = read_system_ram()
    gpu = read_nvidia_gpu()
    return ResourceSnapshot(
        ram_total_gb=total_gb,
        ram_avail_gb=avail_gb,
        ram_used_pct=used_pct,
        gpu_name=gpu.get("gpu_name"),
        vram_used_mb=gpu.get("vram_used_mb"),
        vram_total_mb=gpu.get("vram_total_mb"),
        gpu_util_pct=gpu.get("gpu_util_pct"),
        gpu_temp_c=gpu.get("gpu_temp_c"),
        gpu_power_w=gpu.get("gpu_power_w"),
        gpu_power_limit_w=gpu.get("gpu_power_limit_w"),
        gpu_fan_pct=gpu.get("gpu_fan_pct"),
    )


def check_resource_admission(
    min_free_ram_gb: float = 1.5,
    snapshot: ResourceSnapshot | None = None,
) -> tuple[bool, str, ResourceSnapshot]:
    """Ensure enough free RAM remains before starting another generation round."""
    snap = snapshot or get_resource_snapshot()
    if snap.ram_total_gb > 0 and snap.ram_avail_gb < min_free_ram_gb:
        return (
            False,
            f"系統可用記憶體僅剩 {snap.ram_avail_gb:.2f} GB（低於安全門檻 {min_free_ram_gb:.1f} GB），已自動煞車避免當機。",
            snap,
        )
    return True, "ok", snap


def get_low_priority_mode() -> bool:
    """Return whether background CPU low-priority throttling is enabled."""
    return _low_priority_enabled


def set_process_priority_by_pid(pid: int, low_priority: bool) -> bool:
    """Set Windows priority class for a running PID cleanly; returns True on success."""
    windll = getattr(ctypes, "windll", None)
    if windll is None or pid <= 0:
        return False
    handle = windll.kernel32.OpenProcess(PROCESS_SET_INFORMATION, False, int(pid))
    if not handle:
        return False
    try:
        priority_class = BELOW_NORMAL_PRIORITY_CLASS if low_priority else NORMAL_PRIORITY_CLASS
        return bool(windll.kernel32.SetPriorityClass(handle, priority_class))
    finally:
        windll.kernel32.CloseHandle(handle)


def find_pids_by_image_name(image_name: str) -> list[int]:
    """Find running Windows process PIDs matching image_name via tasklist CSV."""
    pids: list[int] = []
    try:
        proc = subprocess.run(
            ["tasklist", "/FI", f"IMAGENAME eq {image_name}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0:
            return []
        for row in csv.reader(proc.stdout.splitlines()):
            if len(row) >= 2 and row[0].strip().lower() == image_name.lower():
                try:
                    pids.append(int(row[1].strip()))
                except ValueError:
                    continue
    except Exception:
        pass
    return pids


def apply_background_priority(low_priority: bool) -> dict[str, Any]:
    """Toggle CPU background priority for current Atelier process and running llama-server processes."""
    global _low_priority_enabled
    _low_priority_enabled = bool(low_priority)
    llama_pids = find_pids_by_image_name("llama-server.exe")
    updated: list[int] = []
    for pid in [os.getpid(), *llama_pids]:
        if set_process_priority_by_pid(pid, _low_priority_enabled):
            updated.append(pid)
    return {
        "low_priority": _low_priority_enabled,
        "updated_pids": updated,
        "llama_pids": llama_pids,
    }
