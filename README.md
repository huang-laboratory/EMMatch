# EMmatch

## 📄 Overview

EMmatch: accurate alignment of cryo-EM maps through main-chain probability using deep learning.


<a href="#"><img src="https://img.shields.io/badge/Linux-Tested-yellow?logo=Linux&style=for-the-badge"/></a>  <a href="https://mit-license.org/"><img src="https://img.shields.io/badge/MIT-LICENSE-purple?logo=conventionalcommits&style=for-the-badge"/></a>

<a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-v2.4.1-red?logo=PyTorch&style=for-the-badge"/></a>   <a href="https://developer.nvidia.com/cuda-toolkit"><img src="https://img.shields.io/badge/CUDA-v11.8-green?logo=Nvidia&style=for-the-badge"/></a>   <a href="https://python.org"><img src="https://img.shields.io/badge/python-v3.10-blue?logo=python&style=for-the-badge"/></a>

Copyright (C) 2026 Hong Cao*, Ji Chen*, Tao Li, Sheng-You Huang and Huazhong University of Science and Technology


## ✨ Requirements

**Platform**: Linux (Mainly tested on CentOS 7 and Ubuntu).

**GPU**: A GPU with >10 GB memory is recommended. Advanced GPU like A100 is recommended for large maps.

**CUDA**: CUDA>=11.8 is required because mamba needs it.


## ⚡ Installation

<details>
   <summary>1. Download EMmatch</summary>

```bash
git clone https://github.com/huang-laboratory/EMMatch.git
cd EMMatch
```

</details>

<details>
   <summary>2. Create conda environment</summary>

```bash
conda create -n emmatch python=3.10 -y
conda activate emmatch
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
   <summary>5. Install Mamba</summary>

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
   <summary>6. Install EMmatch package</summary>

`pyproject.toml` installs **only** the `emmatch` package (no third-party deps):

```bash
pip install -e . --no-deps
emmatch --version
```

</details>

<details>
   <summary>7. Verify environment</summary>

```bash
bash scripts/verify_env.sh
```

Checks Python, PyTorch/CUDA, Numba, CuPy, EMmatch, optional Mamba, prebuilt Fortran binaries, and model checkpoint path.

</details>

<details>
   <summary>8. Download model checkpoint</summary>

`emmatch run` uses the **BiMCUNet + Mamba** joint model in `emmatch/pipeline/pred_exp_map.py` when the inputs are experimental maps.

After `pip install`, keep exactly one package-level checkpoint entry under **`emmatch/model_weights/`**:

```text
emmatch/model_weights/bimcunet.pt
```

You can make it a regular file or a symlink. With that in place, `emmatch` can be run from **any working directory** without copying weights into each job folder.

**Download model weights (required for exp-map prediction)**

Download the pretrained checkpoint directly from:

```text
http://huanglab.phys.hust.edu.cn/EMmatch/model_weights/bimcunet.pt
```

Place it at:

```bash
cp /path/to/bimcunet.pt emmatch/model_weights/bimcunet.pt
```

Verify:

```bash
python -c "from emmatch.utils.model_checkpoint import resolve_model_checkpoint; print(resolve_model_checkpoint())"
```

> **Note:** Weights are not in git. For editable installs (`pip install -e .`), `emmatch/model_weights/` lives inside your clone.

**Optional overrides**

- Environment variable: `export EMMATCH_MODEL_WEIGHT=/path/to/checkpoint.pt`
- Per run: adjust the internal model path in the code or use the environment variable above

</details>

## 🎯 Usage

EMmatch currently provides four user-facing commands:

| Command           | Description |
| ----------------- | ----------- |
| `emmatch run`     | Run map-to-map alignment (auto: Python GPU when CUDA available, else Fortran). |
| `emmatch transs`  | Apply a rigid transform to a structure. |
| `emmatch transm`  | Apply a rigid transform to a map (Chimera resample on target grid). |
| `emmatch crmsd`   | Calculate RMSD between two structures. |

### `emmatch run`

The main workflow is:

```bash
emmatch run -i1 map1.mrc -i2 map2.mrc -o outdir
```

or, if the moving side is already an atomic model:

```bash
emmatch run -i1 moving_model.pdb -i2 map2.mrc -o outdir
```

`i1` is the **moving** side, and `i2` is the **fixed/reference** side.

After a successful run, EMmatch writes:

- `outdir/transform_rank1.json`
- `outdir/summary.json`

If `--keep_temp` is set, all intermediate files are kept under:

- `outdir/temp/`

Otherwise, `temp/` is removed automatically after the run finishes.

Required arguments:

```text
-i1, --input1   Moving input. Supports map (.mrc/.map/.ccp4) or structure (.pdb/.cif).
-i2, --input2   Fixed/reference input. Supports map only (.mrc/.map/.ccp4).
-o,  --out_dir  Output directory.
```

Common options:

```text
-r1, --resolution1       Resolution of input1 in Angstrom. Recommended 2-15; values below 2 are set to 2 and values above 15 are set to 15. Set -1 to skip deep learning for this input and use the original map. Default: 4.0.
-r2, --resolution2       Resolution of input2 in Angstrom. Same rules as -r1, applied independently. If both are -1, neither map is passed through the network. Default: 4.0.
-g,  --gpu               GPU device id. Default: 0.
-nt, --num_threads       CPU thread count. Default: 16.
-s,  --pred_stride       Sliding-window stride for experimental-map prediction. Default: 32.
-b,  --pred_batch_size   Prediction batch size on GPU. Default: 8.
--consider_class_map     Use class-map guidance in mean-shift / FTMatch.
--exp_pose_mix_alpha     Blend original experimental-map information into pose ranking.
--enhance                Enable both map-pose global search and local refinement.
--keep_temp              Keep all intermediate files under outdir/temp/.
```

<details>
	<summary>Examples:</summary>

**1. Minimal map-to-map alignment**

```bash
emmatch run -i1 map1.mrc -i2 map2.mrc -o outdir
```

**2. Moving structure against a fixed density map**

```bash
emmatch run -i1 moving_model.pdb -i2 target_map.mrc -o outdir
```

**3. Specify map resolutions when known**

```bash
emmatch run -i1 map1.mrc -i2 map2.mrc -o outdir -r1 5.8 -r2 3.8
```

**4. Use class-map guidance**

```bash
emmatch run -i1 map1.mrc -i2 map2.mrc -o outdir --consider_class_map
```

**5. Keep temporary files**

```bash
emmatch run -i1 map1.mrc -i2 map2.mrc -o outdir --keep_temp
```

**6. Use original experimental-map information in pose ranking**

```bash
emmatch run -i1 map1.mrc -i2 map2.mrc -o outdir --exp_pose_mix_alpha auto
```

You can also set a fixed weight, for example:

```bash
emmatch run -i1 map1.mrc -i2 map2.mrc -o outdir --exp_pose_mix_alpha 0.5
```

**7. Enable original-map enhancement sampling**

```bash
emmatch run -i1 map1.mrc -i2 map2.mrc -o outdir --enhance
```
</details>



### `emmatch transs`

Use `transs` to apply `transform_rank1.json` to a structure after `emmatch run`:

```bash
emmatch transs \
  -i moving_model.cif \
  -o moving_to_fixed.cif \
  -tj outdir/transform_rank1.json
```

This is the recommended way to obtain the transformed atomic model when `i1` was a map and you want to place a structure into the aligned fixed frame afterward.

### `emmatch transm`

Use `transm` to apply the same transform to the moving map on the fixed grid using UCSF Chimera 1.x:

```bash
emmatch transm \
  -i map1.mrc \
  -o moving_to_fixed.map \
  -tj outdir/transform_rank1.json \
  --chimera ~/.local/bin/chimera
```

<details>
	<summary>To save the Chimera command script for manual reproduction:</summary>

```bash
emmatch transm \
  -i map1.mrc \
  -o moving_to_fixed.map \
  -tj outdir/transform_rank1.json \
  --chimera ~/.local/bin/chimera \
  -oc outdir/moving_to_fixed.chimera.cmd
```

Then rerun it manually with:

```bash
chimera --nogui outdir/moving_to_fixed.chimera.cmd
```
</details>


### `emmatch crmsd`

Use `crmsd` to compare two structures after alignment:

```bash
emmatch crmsd -r reference.cif -m moving_to_fixed.cif
```


## 🔥 Troubleshooting

- **`numba_cuda False` but `torch cuda_available True`:** common on **WSL** — run `export NUMBA_CUDA_DRIVER=/usr/lib/wsl/lib/libcuda.so.1` (EMmatch sets this automatically at runtime; `verify_env.sh` uses the same helper). Alignment still works via Fortran if the Python GPU path is unavailable.
- **`GreedySearchDecoderOnlyOutput` / Mamba import error:** `transformers` 5.x is incompatible with `mamba-ssm==2.2.0`. Fix: `pip install "transformers>=4.40,<5"`.
- **`cupy` import error:** CuPy wheel must match CUDA version (`cupy-cuda11x` for CUDA 11.8).
- **`predmap` OOM:** reduce batch size or use a GPU with more memory; alignment-only workflows do not need `predmap`.


## 🔄 Updates

<details>
   <summary>2026/06/07 — v1.0.0 public release.</summary>

Initial public release of EMmatch for global and local cryo-EM map alignment and structure-to-map fitting.

- **Input convention:** `input1` = moving (A), `input2` = fixed/reference (B); `-br1` moving resolution, `-br2` fixed resolution.
- Unified `auto` backend for `emmatch run`, `meanshift`, and `ftmatch`.
- Python GPU path: vectorized map2gp, cKDTree merge, seeded FTMatch (seed=1024).
- Precompiled Fortran binaries (`emmatch/bin/*_{ifort,gfortran}`); no Fortran source in the release bundle.
- Validated on Linux HPC with CUDA 11.8 and Python 3.10.

</details>

<details>
   <summary>2026/07/01 — v1.0.1 simplify the use of parameters.</summary>

</details>

<details>
   <summary>2026/12/09 — v1.1.0 package name and resolution handling.</summary>

The Python package and the command-line program are both `emmatch` (`emmatch run`). Version 1.1.0.

- **Resolution range.** `-r1` and `-r2` are recommended between 2 and 15 Å. A value below 2 is set to 2, and a value above 15 is set to 15. Out-of-range input is not rejected.
- **Skip deep learning.** Set a resolution to `-1` to keep that map on the original-density path. Mean shift then uses the ChimeraX-like automatic contour. The two inputs are independent: `-1` on one side does not change the other. If both are `-1`, neither map is passed through the network.
- Place `bimcunet.pt` at `emmatch/model_weights/bimcunet.pt` before a run that uses deep learning.

</details>


## 📝 Citation

If you find our work useful, please cite our related paper:

```
@article{EMmatch,
	title = {EMmatch: accurate alignment of cryo-EM maps through main-chain probability using deep learning},
	author = {Hong Cao, Ji Chen, Tao Li, Sheng-You Huang},
	journal = {In submission},
	year = {2026},
}
```

EMmatch uses the BiMCUNet architecture from [EMReady2](https://github.com/huang-laboratory/EMReady); please also cite the EMReady2 paper when applicable.
