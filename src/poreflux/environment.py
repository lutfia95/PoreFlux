import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version


def inspect():
    report = dict(
        platform=platform.platform(),
        architecture=platform.machine(),
        python=sys.version,
        executable=sys.executable,
        cores=os.cpu_count(),
        disk_free_bytes=shutil.disk_usage(".").free,
        conda=os.getenv("CONDA_PREFIX"),
        virtualenv=os.getenv("VIRTUAL_ENV"),
    )
    try:
        report["memory_bytes"] = os.sysconf("SC_PHYS_PAGES") * os.sysconf(
            "SC_PAGE_SIZE"
        )
    except (OSError, ValueError):
        report["memory_bytes"] = None
    for name in (
        "torch",
        "numpy",
        "h5py",
        "pyarrow",
        "pod5",
        "pyslow5",
        "pysam",
        "ont-remora",
    ):
        try:
            report[name] = version(name)
        except PackageNotFoundError:
            report[name] = None
    for name in (
        "samtools",
        "minimap2",
        "dorado",
        "slow5tools",
        "blue-crab",
        "uncalled4",
        "nvcc",
    ):
        exe = shutil.which(name)
        report[name] = None
        if exe:
            result = subprocess.run([exe, "--version"], capture_output=True, timeout=20)
            report[name] = dict(
                path=exe,
                version=(result.stdout or result.stderr)
                .decode(errors="replace")
                .splitlines()[:2],
            )
    if report["torch"]:
        import torch

        report.update(
            cuda=torch.version.cuda,
            cuda_available=torch.cuda.is_available(),
            gpus=[
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ],
        )
    return report
