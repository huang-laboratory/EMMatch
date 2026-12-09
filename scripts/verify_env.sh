#!/usr/bin/env bash
# Quick sanity check after installation.
set -euo pipefail

echo "=== Python ==="
python --version

echo "=== PyTorch / CUDA ==="
python -c "import torch; print('torch', torch.__version__); print('cuda', torch.version.cuda); print('cuda_available', torch.cuda.is_available())"

echo "=== CXX11 ABI (for mamba wheels) ==="
python -c "import torch; print('_GLIBCXX_USE_CXX11_ABI', torch._C._GLIBCXX_USE_CXX11_ABI); print('compiled_with_cxx11_abi', torch.compiled_with_cxx11_abi())"

echo "=== Numba CUDA (EMmatch auto backend) ==="
python -c "
from emmatch.utils.runtime_config import configure_wsl_cuda_driver, detect_gpu_backends
driver = configure_wsl_cuda_driver()
if driver:
    print('NUMBA_CUDA_DRIVER', driver)
status = detect_gpu_backends()
print('torch_cuda', status.torch_cuda)
print('numba_cuda', status.numba_cuda)
if status.torch_cuda and (not status.numba_cuda):
    print('hint: on WSL try: export NUMBA_CUDA_DRIVER=/usr/lib/wsl/lib/libcuda.so.1')
"

echo "=== CuPy ==="
python -c "import cupy as cp; print('cupy', cp.__version__); print('devices', cp.cuda.runtime.getDeviceCount())"

echo "=== EMmatch ==="
python -c "import emmatch; print('emmatch', emmatch.__version__)"
emmatch --version

echo "=== Optional: model checkpoint (exp-map run) ==="
python -c "
from emmatch.utils.model_checkpoint import get_model_weights_dir, resolve_model_checkpoint
print('model_weights_dir:', get_model_weights_dir())
try:
    print('resolved_bimcunet:', resolve_model_checkpoint('bimcunet.pt'))
except Exception as e:
    print('model checkpoint: missing —', e)
"

echo "=== Optional: Mamba (exp-map prediction) ==="
python -c "
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)
try:
    import mamba_ssm
    import causal_conv1d
    print('mamba_ssm OK')
except Exception as e:
    print('mamba import failed (exp-map prediction disabled):', e)
    if 'GreedySearchDecoderOnlyOutput' in str(e):
        print('hint: transformers 5.x breaks mamba-ssm 2.2.0; run: pip install \"transformers>=4.40,<5\"')
"

echo "=== Optional: Fortran binaries ==="
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for b in emmatch_meanshift_ifort emmatch_meanshift_gfortran emmatch_ftmatch_ifort emmatch_ftmatch_gfortran; do
  if [[ -x "${ROOT}/emmatch/bin/${b}" ]]; then
    echo "${b}: OK"
  else
    echo "${b}: missing (expected prebuilt binary in release bundle)"
  fi
done

echo "=== done ==="
