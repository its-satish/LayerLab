from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil


def collect_diagnostics() -> dict[str, Any]:
    gpus: list[dict[str, Any]] = []
    cuda_available = False
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0:
                for idx, line in enumerate(proc.stdout.strip().splitlines()):
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 4:
                        gpus.append({
                            "index": idx,
                            "name": parts[0],
                            "vram_total_mb": int(parts[1]),
                            "vram_free_mb": int(parts[2]),
                            "driver": parts[3],
                        })
                cuda_available = len(gpus) > 0
        except (subprocess.SubprocessError, OSError, ValueError):
            cuda_available = False

    disk = shutil.disk_usage(Path.cwd())
    mem = psutil.virtual_memory()
    ffmpeg_path = shutil.which("ffmpeg")

    packages: dict[str, str | None] = {}
    for pkg in ("fastapi", "pydantic", "uvicorn", "torch", "numpy", "onnx"):
        spec = importlib.util.find_spec(pkg)
        if spec is None:
            packages[pkg] = None
        else:
            try:
                mod = __import__(pkg)
                packages[pkg] = getattr(mod, "__version__", "installed")
            except (ImportError, AttributeError):
                packages[pkg] = "installed"

    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count() or 1,
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "ram_available_gb": round(mem.available / (1024**3), 2),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "cuda_detected": cuda_available,
        "gpus": gpus,
        "ffmpeg_available": ffmpeg_path is not None,
        "ffmpeg_path": ffmpeg_path,
        "packages": packages,
        "recommended_device": "cuda:0" if cuda_available else "cpu",
    }
