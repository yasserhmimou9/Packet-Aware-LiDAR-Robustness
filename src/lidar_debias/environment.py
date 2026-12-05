"""Best-effort environment inventory; unavailable fields stay explicit."""

import ctypes
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def command_output(args: list[str]) -> dict:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=30, check=False)
        return {
            "exit_code": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"exit_code": None, "stdout": "", "stderr": str(exc)}


def collect_environment(root: str | Path = ".") -> dict:
    root = Path(root).resolve()
    packages = {}
    for name in (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "torch",
        "open3d",
        "matplotlib",
        "PyYAML",
        "pytest",
        "ruff",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    cpu = platform.processor() or None
    memory = {"total_bytes": None, "available_bytes": None, "source": "unavailable"}
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
        except OSError:
            pass

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong)
                for name in (
                    "total",
                    "available",
                    "page_total",
                    "page_available",
                    "virtual_total",
                    "virtual_available",
                    "extended_available",
                )
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            memory = {
                "total_bytes": status.total,
                "available_bytes": status.available,
                "source": "Windows GlobalMemoryStatusEx",
            }
    torch_info = {"import_ok": False, "cuda_available": None}
    try:
        import torch

        torch_info = {
            "import_ok": True,
            "version": torch.__version__,
            "cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "cudnn_version": torch.backends.cudnn.version(),
            "device_count": torch.cuda.device_count(),
        }
        if torch_info["cuda_available"]:
            torch_info["devices"] = [
                {
                    "name": torch.cuda.get_device_properties(i).name,
                    "total_memory_bytes": torch.cuda.get_device_properties(i).total_memory,
                }
                for i in range(torch.cuda.device_count())
            ]
    except (ImportError, OSError, RuntimeError) as exc:
        torch_info["error"] = str(exc)
    candidates = [
        root / ".venv",
        Path.home() / ".virtualenvs",
        Path.home() / "miniconda3/envs",
        Path.home() / "anaconda3/envs",
    ]
    return {
        "observed_utc": datetime.now(UTC).isoformat(),
        "os": platform.platform(),
        "python": sys.version,
        "python_executable": sys.executable,
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "isolated_environment": sys.prefix != sys.base_prefix,
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "ram": memory,
        "disk": shutil.disk_usage(root)._asdict(),
        "packages": packages,
        "gpu_query": command_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
        ),
        "nvidia_smi": command_output(["nvidia-smi"]),
        "cuda_compiler": command_output(["nvcc", "--version"]),
        "torch": torch_info,
        "git": command_output(["git", "--version"]),
        "uv": command_output(["uv", "--version"]),
        "archive_utility": command_output(["tar", "--version"]),
        "python_launcher_inventory": command_output(["py", "-0p"]),
        "environment_search": {str(p): p.exists() for p in candidates},
        "environment_search_scope": "Known local venv/conda locations only; not exhaustive",
        "discovery_limitations": [
            "CIM queries unavailable in sandbox; registry and Win32 fallback used",
            "nvidia-smi CUDA version describes driver capability, not a toolkit installation",
        ],
    }


def main():
    print(json.dumps(collect_environment(), indent=2))


if __name__ == "__main__":
    main()
