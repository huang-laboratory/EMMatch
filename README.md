# EMAlign

## ✨ Overview

EMAlign: accurate alignment of cryo-EM maps through main-chain probability using deep learning.

Dual backend design:

- **Python GPU** (default when CUDA is available): Numba CUDA mean-shift + CuPy FFT + GPU simplex refinement.
- **Fortran reference** (CPU / no-GPU fallback): precompiled binaries shipped in `emalign/bin/` (`*_ifort`, `*_gfortran`).

<a href="#"><img src="https://img.shields.io/badge/Linux-Tested-yellow?logo=Linux&style=for-the-badge"/></a>  <a href="https://mit-license.org/"><img src="https://img.shields.io/badge/MIT-LICENSE-purple?logo=conventionalcommits&style=for-the-badge"/></a>

<a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-v2.4.1-red?logo=PyTorch&style=for-the-badge"/></a>   <a href="https://developer.nvidia.com/cuda-toolkit"><img src="https://img.shields.io/badge/CUDA-v11.8-green?logo=Nvidia&style=for-the-badge"/></a>   <a href="https://python.org"><img src="https://img.shields.io/badge/python-v3.10-blue?logo=python&style=for-the-badge"/></a>

Copyright (C) 2026 Hong Cao*, Ji Chen*, Tao Li, Sheng-You Huang and Huazhong University of Science and Technology

## ✨ Updates

<details>
   <summary>2026/06/07 — v1.0.0 public release.</summary>

Initial public release of EMAlign for global and local cryo-EM map alignment and structure-to-map fitting.

- **Input convention:** `input1` = moving (A), `input2` = fixed/reference (B); `-br1` moving resolution, `-br2` fixed resolution.
- Unified `auto` backend for `emalign run`, `meanshift`, and `ftmatch`.
- Python GPU path: vectorized map2gp, cKDTree merge, seeded FTMatch (seed=1024).
- Precompiled Fortran binaries (`emalign/bin/*_{ifort,gfortran}`); no Fortran source in the release bundle.
- Validated on Linux HPC with CUDA 11.8 and Python 3.10.

</details>

## ✨ Requirements

| Component              | Version / note                                          |
| ---------------------- | ------------------------------------------------------- |
| **Platform**           | Linux (tested on CentOS 7)                              |
| **Python**             | 3.10                                                    |
| **CUDA**               | ≥ 11.8 (Python GPU path; `predmap` also needs CUDA)     |
| **GPU**                | ≥ 8 GB VRAM recommended for typical maps                |
| **Fortran backend**  | Precompiled binaries in `emalign/bin/` (ifort + gfortran); no compiler needed |

**Compatibility note:** `cupy-cuda11x` must match the CUDA major version (11.x). PyTorch, Numba CUDA, and CuPy should all target the **same** CUDA 11.8 runtime. Mamba wheels must match **torch version + CXX11 ABI** (see Installation step 5). Keep **`transformers>=4.40,<5`** for `mamba-ssm==2.2.0` (transformers 5.x breaks Mamba import).

## ✨ Installation

<details>
   <summary>1. Download EMAlign</summary>

```bash
git clone https://github.com/huang-laboratory/EMAlign.git
cd EMAlign
```

</details>

<details>
   <summary>2. Create conda environment</summary>

```bash
conda create -n emalign python=3.10 -y
conda activate emalign
```

</details>

<details>
   <summary>3. Install PyTorch (CUDA 11.8)</summary>

```bash
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 \
  --index-url https://download.pytorch.org/whl/cu118
```

Verify:

```bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

Expected:

```text
2.4.1+cu118
11.8
True
```

</details>

<details>
   <summary>4. Install core packages</summary>

```bash
pip install -r requirements.txt
```

This installs NumPy, SciPy, **Numba** (CPU + CUDA JIT), **CuPy** (`cupy-cuda11x`), mrcfile, Biopython, and predmap-related Python deps.

**CuPy / CUDA:** if your cluster uses CUDA 12.x, replace `cupy-cuda11x` in `requirements.txt` with the matching CuPy wheel (e.g. `cupy-cuda12x`) and use the corresponding PyTorch CUDA build.

</details>

<details>
   <summary>5. Install Mamba (for `emalign predmap` only)</summary>

Alignment (`run` / `meanshift` / `ftmatch`) does **not** require Mamba. Install only if you need experimental-map prediction:

```bash
pip install -r requirements_mamba.txt
```

**Manual Mamba install (offline / GitHub blocked)**

If `requirements_mamba.txt` fails, follow the same procedure as [EMReady2](https://github.com/huang-laboratory/EMReady2):

**Step A — check PyTorch CUDA and CXX11 ABI**

```bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda)"
python -c "import torch; print(torch._C._GLIBCXX_USE_CXX11_ABI); print(torch.compiled_with_cxx11_abi())"
```

Example output:

```text
2.4.1+cu118
11.8
False
False
```

**Step B — download matching wheels** (on a machine with browser access)

- [causal-conv1d v1.4.0 releases](https://github.com/Dao-AILab/causal-conv1d/releases/tag/v1.4.0)
- [mamba-ssm v2.2.0 releases](https://github.com/state-spaces/mamba/releases/tag/v2.2.0)

Pick the wheel whose tags match **cp310**, **cu118**, **torch2.4**, and your **cxx11abi** flag (`TRUE` or `FALSE`). Example filename pattern:

```text
causal_conv1d-1.4.0+cu118torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
mamba_ssm-2.2.0+cu118torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
```

**Step C — install locally**

```bash
pip install /path/to/causal_conv1d-....whl
pip install /path/to/mamba_ssm-....whl
```

</details>

<details>
   <summary>6. Install EMAlign package</summary>

`pyproject.toml` installs **only** the `emalign` package (no third-party deps):

```bash
pip install -e . --no-deps
emalign --version
```

</details>

<details>
   <summary>7. Verify environment</summary>

```bash
bash scripts/verify_env.sh
```

Checks Python, PyTorch/CUDA, Numba, CuPy, EMAlign, optional Mamba, prebuilt Fortran binaries, and model checkpoint path.

</details>

<details>
   <summary>8. Model checkpoint (exp-map → mc/class prediction)</summary>

`emalign run` (when inputs are **experimental maps**, `-i1e` / `-i2e`) and `emalign predmap` both call the **BiMCUNet + Mamba** joint model in `emalign/pipeline/pred_exp_map.py`.

After `pip install`, keep exactly one package-level checkpoint entry under **`emalign/model_weights/`**:

```text
emalign/model_weights/bimcunet.pt
```

You can make it a regular file or a symlink. With that in place, `emalign` can be run from **any working directory** without copying weights into each job folder.

**Download model weights (required for exp-map prediction)**

GitHub does not host large checkpoint files. Download the pretrained weights from the Huang Laboratory EMAlign page:

```text
http://huanglab.phys.hust.edu.cn/EMAlign
```

Official release file: **`EMAlign_BiMCUNet_apix1p0_2026v0.pt`**

**One-time setup (recommended)**

```bash
# After: pip install -e .
WEIGHT_DIR=$(python -c "from emalign.utils.model_checkpoint import get_model_weights_dir; print(get_model_weights_dir())")
ln -sf /path/to/EMAlign_BiMCUNet_apix1p0_2026v0.pt "$WEIGHT_DIR/bimcunet.pt"
```

Verify:

```bash
python -c "from emalign.utils.model_checkpoint import resolve_model_checkpoint; print(resolve_model_checkpoint())"
```

> **Note:** Weights are not in git. For editable installs (`pip install -e .`), `emalign/model_weights/` lives inside your clone. For normal installs, it is under the conda/env site-packages path printed by `get_model_weights_dir()`.

**Optional overrides**

- Environment variable: `export EMALIGN_MODEL_WEIGHT=/path/to/checkpoint.pt`
- Per command: `-pmw` (`emalign run`) or `-mp` (`emalign predmap`)

</details>

## ✨ Usage

**Input convention:** `input1` / `-i1*` is the **moving** side (A); `input2` / `-i2*` is the **fixed/reference** side (B).  
Resolutions: `-br1` = moving, `-br2` = fixed.

**Core workflow:** EMAlign is a **map-to-map** rigid alignment method (experimental density → predicted main-chain maps → LDPS → FTMatch). The primary command is `emalign run` with **two experimental maps** (`-i1e`, `-i2e`). Structure fitting is **optional**—use it when you already have an atomic model for the moving map and want it placed into the fixed frame.

**Map-only run outputs:** `transform_rank1.json` (rigid transform moving → fixed). Intermediate prediction / LDPS / match folders are removed by default unless `--keep_temp`.

**Structure outputs (optional, two equivalent paths):**

1. **One step:** add `-i1s moving.cif` to the `emalign run` command below → EMAlign writes **`moving_to_fixed.cif`** (or `.pdb`) at the output directory root.

```bash
emalign run -bo output_dir/ \
  -i1e moving_exp.mrc \
  -i2e fixed_exp.mrc \
  -br1 5.8 -br2 3.8 \
  -ba 1.0 -bnt 16 -bg 0
```

2. **Two steps:** run the command above **without** `-i1s`, then apply the transform with `emalign transs`:

```bash
emalign transs \
  -i moving.cif \
  -o moving_to_fixed.cif \
  --transform_json output_dir/transform_rank1.json
```

(`transs` reads `moving_to_fixed` from the JSON by default; you can also pass rotation/translation flags directly—see `emalign transs --help`.)

---

### Map-to-map alignment from two experimental maps (recommended)

Predict mc/class maps from both densities, extract LDPS, run FTMatch, write **`transform_rank1.json`**.

**Prerequisites:** Mamba stack (Installation step 5) and model weights (Installation step 8), *or* pass `-pmw` explicitly.

See the canonical `emalign run` example above. To align structure in one command, add `-i1s`:

```bash
emalign run -bo output_dir/ \
  -i1e moving_exp.mrc \
  -i2e fixed_exp.mrc \
  -i1s moving.cif \
  -br1 5.8 -br2 3.8 \
  -ba 1.0 -bnt 16 -bg 0
```

→ produces `transform_rank1.json` and **`moving_to_fixed.cif`** (no separate `transs` step).

### Class map in mean-shift / FTMatch

By default, class labels are **ignored** during mean-shift and FTMatch (all LDPS treated as one class). Pass **`--consider_class_map`** to use class maps (protein=1, nucleic=2):

- **Exp-map inputs** (`-i1e`/`-i2e`): BiMCUNet predicts mc/class maps; `--consider_class_map` enables them in mean-shift/FTMatch.
- **Precomputed maps**: supply `-i1c`/`-i2c` together with `-i1m`/`-i2m` (class values 0/1/2).

```bash
emalign run -bo output_dir/ \
  -i1e moving_exp.mrc \
  -i2e fixed_exp.mrc \
  -br1 5.8 -br2 3.8 \
  --consider_class_map \
  -ba 1.0 -bnt 16 -bg 0
```

With user-provided mc/class maps:

```bash
emalign run -bo output_dir/ \
  -i1m moving_mc_pred.mrc -i1c moving_class_pred.mrc \
  -i2m fixed_mc_pred.mrc -i2c fixed_class_pred.mrc \
  -br1 5.8 -br2 3.8 \
  --consider_class_map \
  -ba 1.0 -bnt 16 -bg 0
```

### Force Fortran backend

`emalign run` uses **`auto`** by default: Python GPU when Numba CUDA is available, otherwise prebuilt Fortran binaries. To force Fortran:

```bash
emalign run -bpl fortran -bo output_dir/ \
  -i1e moving_exp.mrc \
  -i2e fixed_exp.mrc \
  -br1 5.8 -br2 3.8 \
  -ba 1.0 -bnt 16 -bg 0
```

Select the prebuilt variant with `--fortran_compiler ifort|gfortran` or `EMALIGN_FORTRAN_COMPILER` (see **Backend selection** below).

### Predict mc/class maps from experimental map (optional)

With weights in `emalign/model_weights/` (Installation step 8):

```bash
emalign predmap -i exp_map.mrc -o pred_out/ -bg 0
```

Outputs: `pred_out/mc_pred.mrc`, `pred_out/class_pred.mrc`.

Requires Mamba stack (Installation step 5) and a CUDA GPU (Mamba weights do not run on CPU).

### Other commands

| Command           | Description                          |
| ----------------- | ------------------------------------ |
| `emalign run`     | Map-to-map alignment (default workflow) |
| `emalign transs`  | Apply `transform_rank1.json` (or explicit rotation/translation) to a structure |
| `emalign transm`  | Apply rigid transform to a map       |
| `emalign crmsd`   | RMSD vs reference (`--atom_scope single|backbone|all`; default `single` = CA+C3′) |
| `emalign applymm` | Apply MMalign matrix to a structure  |

## ✨ Backend selection

| Command             | CUDA (Numba) available | Otherwise |
| ------------------- | ---------------------- | --------- |
| `emalign run`       | Python GPU             | Fortran   |
| `emalign meanshift` | Python GPU             | Fortran   |
| `emalign ftmatch`   | Python GPU             | Fortran   |

Override: `--pipeline_backend fortran|python` (`run`) or `--backend fortran|python` (`meanshift`, `ftmatch`). Select prebuilt Fortran variant with `--fortran_compiler ifort|gfortran` or `EMALIGN_FORTRAN_COMPILER`.

Python GPU stack:

- map2gp: NumPy vectorized
- mean-shift shift: Numba CUDA
- merge: SciPy cKDTree
- FTMatch: Numba CUDA + CuPy FFT, simplex seed **1024**

## ✨ Key defaults (jchen / global_alignment compatible)

| Parameter            | Default | Flag              |
| -------------------- | ------- | ----------------- |
| Mean-shift threshold | 6.5     | `-ms1t` / `-ms2t` |
| Max shift            | 1.5 Å   | `-msms`           |
| Merge cut            | 2.0 Å   | `-msmc`           |
| Apix                 | 1.0     | `-ba`             |
| Threads              | 16      | `-bnt`            |
| FTMatch seed         | 1024    | `-brs`            |

## ✨ Troubleshooting

- **`numba_cuda False` but `torch cuda_available True`:** common on **WSL** — run `export NUMBA_CUDA_DRIVER=/usr/lib/wsl/lib/libcuda.so.1` (EMAlign sets this automatically at runtime; `verify_env.sh` uses the same helper). Alignment still works via Fortran if the Python GPU path is unavailable.
- **`GreedySearchDecoderOnlyOutput` / Mamba import error:** `transformers` 5.x is incompatible with `mamba-ssm==2.2.0`. Fix: `pip install "transformers>=4.40,<5"`.
- **`cupy` import error:** CuPy wheel must match CUDA version (`cupy-cuda11x` for CUDA 11.8).
- **`Fortran binary not found`:** ensure the four prebuilt files exist under `emalign/bin/` (`emalign_meanshift_{ifort,gfortran}`, `emalign_ftmatch_{ifort,gfortran}`), or use the Python GPU path (`auto` on a GPU node).
- **Mamba install fails:** use manual wheels (Installation step 5); do not mix cxx11abi TRUE/FALSE wheels with your torch build.
- **`predmap` OOM:** reduce batch size or use a GPU with more memory; alignment-only workflows do not need `predmap`.

## ✨ Citation

If you find our work useful, please cite our related paper:

```
@article{EMAlign,
	title = {EMAlign: accurate alignment of cryo-EM maps through main-chain probability using deep learning},
	author = {Hong Cao, Ji Chen, Tao Li, Sheng-You Huang},
	journal = {In submission},
	year = {2026},
}
```

EMAlign uses the BiMCUNet architecture from [EMReady2](https://github.com/huang-laboratory/EMReady2); please also cite the EMReady2 paper when applicable.

## ✨ License

MIT License
