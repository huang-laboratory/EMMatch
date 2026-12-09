from __future__ import annotations

import os
import platform
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple


@dataclass(frozen=True)
class GpuBackendStatus:
    torch_cuda: bool
    numba_cuda: bool
    device_name: str = ""
    free_mem_bytes: int = 0
    total_mem_bytes: int = 0

    @property
    def any_cuda(self) -> bool:
        return bool(self.torch_cuda or self.numba_cuda)


def configure_wsl_cuda_driver() -> str | None:
    """
    On WSL, Numba can pick an unusable libcuda stub before the real driver.
    Point it explicitly at the WSL-shipped driver when available.
    """
    if os.environ.get("NUMBA_CUDA_DRIVER"):
        return os.environ["NUMBA_CUDA_DRIVER"]

    release = str(platform.uname().release).lower()
    if "wsl" not in release:
        return None

    driver_path = Path("/usr/lib/wsl/lib/libcuda.so.1")
    if not driver_path.exists():
        return None

    os.environ["NUMBA_CUDA_DRIVER"] = str(driver_path)
    return str(driver_path)


def detect_gpu_backends() -> GpuBackendStatus:
    configure_wsl_cuda_driver()

    torch_cuda = False
    numba_cuda = False
    device_name = ""
    free_mem_bytes = 0
    total_mem_bytes = 0

    try:
        import torch

        torch_cuda = bool(torch.cuda.is_available())
        if torch_cuda:
            dev_id = int(torch.cuda.current_device())
            device_name = str(torch.cuda.get_device_name(dev_id))
            free_mem_bytes, total_mem_bytes = map(int, torch.cuda.mem_get_info(dev_id))
    except Exception:
        torch_cuda = False

    try:
        from numba import cuda

        numba_cuda = bool(cuda.is_available())
    except Exception:
        numba_cuda = False

    return GpuBackendStatus(
        torch_cuda=torch_cuda,
        numba_cuda=numba_cuda,
        device_name=device_name,
        free_mem_bytes=int(free_mem_bytes),
        total_mem_bytes=int(total_mem_bytes),
    )


def resolve_use_gpu(gpu: str, use_cpu: bool, status: GpuBackendStatus) -> Tuple[bool, str]:
    if bool(use_cpu):
        return False, "forced by --use_cpu"
    dv = str(gpu or "").strip().lower()
    if dv in {"", "none", "cpu"}:
        return False, "gpu disabled"
    if status.any_cuda:
        return True, "cuda backend available"
    return False, "no cuda backend available (torch/numba)"


def resolve_numeric_backend(use_gpu: bool, status: GpuBackendStatus) -> str:
    """
    Choose the numeric backend for search/refine kernels.
    Priority:
    - numba
    - cpu
    """
    if not bool(use_gpu):
        return "cpu"
    if bool(status.numba_cuda):
        return "numba"
    return "cpu"


def configure_threading(num_threads: int, stacksize_mb: int) -> Dict[str, str]:
    nt = max(int(num_threads), 1)
    stk = max(int(stacksize_mb), 1)

    env_updates = {
        "OMP_NUM_THREADS": str(nt),
        "OPENBLAS_NUM_THREADS": str(nt),
        "MKL_NUM_THREADS": str(nt),
        "VECLIB_MAXIMUM_THREADS": str(nt),
        "NUMEXPR_NUM_THREADS": str(nt),
    }
    # Intel OpenMP (ifort) uses KMP_STACKSIZE; setting both triggers OMP Warning #181.
    if shutil.which("ifort") is not None:
        env_updates["KMP_STACKSIZE"] = f"{stk}M"
        os.environ.pop("OMP_STACKSIZE", None)
    else:
        env_updates["OMP_STACKSIZE"] = f"{stk}M"
        os.environ.pop("KMP_STACKSIZE", None)
    for k, v in env_updates.items():
        os.environ[k] = v

    try:
        import torch

        torch.set_num_threads(nt)
        try:
            torch.set_num_interop_threads(max(1, min(nt, 4)))
        except Exception:
            pass
    except Exception:
        pass

    try:
        from numba import set_num_threads

        set_num_threads(nt)
    except Exception:
        pass

    return env_updates


def resolve_alignment_backend(
    backend_choice: str = "auto",
    *,
    gpu_status: GpuBackendStatus | None = None,
    use_cpu: bool = False,
    command: str = "run",
) -> tuple[str, GpuBackendStatus]:
    """Pick python (GPU) or fortran. auto → python when numba CUDA is available."""
    if gpu_status is None:
        gpu_status = detect_gpu_backends()
    choice = str(backend_choice or "auto").strip().lower()
    has_cuda = bool(gpu_status.numba_cuda)
    if choice == "fortran":
        return "fortran", gpu_status
    if choice == "python":
        if not has_cuda:
            print(f"# [{command}] backend=python requires numba CUDA; falling back to fortran")
            return "fortran", gpu_status
        return "python", gpu_status
    if has_cuda and not bool(use_cpu):
        return "python", gpu_status
    if not has_cuda:
        print(f"# [{command}] numba CUDA unavailable; using fortran backend")
    return "fortran", gpu_status


def resolve_pipeline_backend(args, gpu_status) -> str:
    """Choose fortran (reference) or python GPU path for `emmatch run`."""
    backend, _ = resolve_alignment_backend(
        str(getattr(args, "pipeline_backend", "auto")),
        gpu_status=gpu_status,
        use_cpu=bool(getattr(args, "use_cpu", False)),
        command="Run",
    )
    return backend
