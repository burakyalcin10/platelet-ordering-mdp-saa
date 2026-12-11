"""Data summary: hospital rates, weekday means, overdispersion, hardware."""
from __future__ import annotations

import ctypes
import json
import os
import platform
import sys

import numpy as np

from experiments.config import Config, cli_config
from perishable.data import hospital_rates, load_aachen


def _cpu_name() -> str:
    """Processor name as the OS reports it (e.g. "AMD Ryzen 7 ..."); platform.processor() if unknown."""
    try:
        if sys.platform == "win32":
            import winreg
            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _ram_gb() -> float | None:
    try:
        class MEMSTAT(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MEMSTAT()
        st.dwLength = ctypes.sizeof(MEMSTAT)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return round(st.ullTotalPhys / 2**30, 1)
    except Exception:
        return None


def run(cfg: Config) -> None:
    df = load_aachen()
    out = {"hospital": {
        "2008-2015": hospital_rates(df, range(2008, 2016)),
        "2016-2018": hospital_rates(df, cfg.TEST_YEARS),
        "by_year": {str(y): hospital_rates(df, [y]) for y in range(2008, 2019)},
    }}
    for y, r in out["hospital"]["by_year"].items():
        r["dispersion"] = r["var_demand"] / r["mean_demand"]
    out["weekday_mean"] = {
        "2008-2018": df.groupby("weekday").demand.mean().round(3).tolist(),
        "2016-2018": df[df.year.isin(cfg.TEST_YEARS)].groupby("weekday").demand.mean().round(3).tolist(),
    }
    out["days"] = int(len(df))
    out["hardware"] = {
        "processor": platform.processor(), "cpu_name": _cpu_name(), "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "ram_gb": _ram_gb(),
        "python": sys.version.split()[0], "numpy": np.__version__,
    }
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "data_summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    run(cli_config())
