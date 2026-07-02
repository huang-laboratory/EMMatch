from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Iterable

import numpy as np

from emalign.utils.misc_utils import get_timestamp
from emalign.io.mrc_io import parse_and_shift_mrc, write_mrc


class PredictorNotReadyError(RuntimeError):
    pass


BOX_SIZE_DEFAULT = 64


def min_retain_size_for_stride(box_size: int, stride: int) -> int:
    return max(int(stride), int(box_size) - 2 * int(stride))


def _normalize_exp_map(exp_map: np.ndarray, percentile: float) -> np.ndarray:
    positive = exp_map[exp_map > 0]
    if positive.size == 0:
        return np.zeros_like(exp_map, dtype=np.float32)
    vmax = float(np.percentile(positive, percentile))
    if vmax <= 0:
        return np.zeros_like(exp_map, dtype=np.float32)
    clipped = np.clip(exp_map, a_min=0.0, a_max=vmax).astype(np.float32, copy=False)
    mean = float(clipped.mean())
    std = float(clipped.std())
    if std < 1e-8:
        return np.zeros_like(clipped, dtype=np.float32)
    return ((clipped - mean) / std).astype(np.float32, copy=False)


def _compute_padded_dim(size: int, box_size: int, stride: int) -> int:
    if size <= box_size:
        return box_size
    return box_size + math.ceil((size - box_size) / stride) * stride


def _pad_axis(size: int, box_size: int, stride: int, pad_size: int) -> tuple[int, int, int]:
    inner = int(size) + 2 * int(pad_size)
    target = _compute_padded_dim(inner, box_size, stride)
    extra = target - inner
    pad_before = int(pad_size) + extra // 2
    pad_after = int(pad_size) + (extra - extra // 2)
    return target, pad_before, pad_after


def _pad_map_for_tiling(
    map_zyx: np.ndarray,
    box_size: int,
    stride: int,
    pad_size: int | None = None,
) -> tuple[np.ndarray, tuple[int, int, int], tuple[int, int, int]]:
    z, y, x = map_zyx.shape
    if pad_size is None:
        pad_size = int(box_size) // 2
    pz, pz0, _pz1 = _pad_axis(z, box_size, stride, pad_size)
    py, py0, _py1 = _pad_axis(y, box_size, stride, pad_size)
    px, px0, _px1 = _pad_axis(x, box_size, stride, pad_size)
    padded = np.zeros((pz, py, px), dtype=np.float32)
    padded[pz0 : pz0 + z, py0 : py0 + y, px0 : px0 + x] = map_zyx
    return padded, (z, y, x), (pz0, py0, px0)


def _sliding_starts(size: int, box_size: int, stride: int) -> Iterable[int]:
    if size <= box_size:
        yield 0
        return
    end = size - box_size
    value = 0
    while value <= end:
        yield value
        value += stride


def _load_checkpoint_payload(model_path: str):
    try:
        import torch
    except Exception as exc:
        raise PredictorNotReadyError("torch is required for exp-map prediction") from exc

    return torch.load(model_path, map_location="cpu", weights_only=True)


def _checkpoint_requires_cuda(payload) -> bool:
    if not isinstance(payload, dict):
        return False

    model_cfg = (payload.get("config", {}) or {}).get("model", {}) or {}
    for key in ("arch", "architecture", "backbone", "model_type", "name"):
        value = str(model_cfg.get(key, "")).strip().lower()
        if "mamba" in value:
            return True

    state_dict = payload.get("model", payload)
    if isinstance(state_dict, dict):
        return any("mamba" in str(k).lower() for k in state_dict.keys())
    return False


def _load_model(payload, device):
    model_cfg = {}
    if isinstance(payload, dict):
        model_cfg = (payload.get("config", {}) or {}).get("model", {}) or {}
    try:
        from emalign.models import BiMCUnetMultiTask
    except Exception as exc:
        raise PredictorNotReadyError(
            "Failed to import local BiMCUnet model stack. "
            "Please ensure model runtime dependencies are installed "
            "(torch/einops and mamba CUDA extensions such as selective_scan_cuda)."
        ) from exc

    out_channels = int(model_cfg.get("out_channels", 4))
    if out_channels != 4:
        raise PredictorNotReadyError(
            f"Checkpoint out_channels={out_channels}, but EMAlign experimental-map prediction requires joint out_channels=4 (mc+class)."
        )

    model = BiMCUnetMultiTask(
        in_channels=int(model_cfg.get("in_channels", 1)),
        out_channels=out_channels,
        base_dim=int(model_cfg.get("base_dim", 32)),
        patch_size=int(model_cfg.get("patch_size", 4)),
        block_config=list(model_cfg.get("block_config", [2, 2, 2, 2, 2, 2, 2])),
    )
    state_dict = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    clean_state = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state, strict=True)
    model.to(device)
    model.eval()
    return model


def _inference_full_map(model, exp_map_zyx: np.ndarray, box_size: int, stride: int, batch_size: int, device):
    import torch

    padded_map, original_shape, crop_start = _pad_map_for_tiling(exp_map_zyx, box_size=box_size, stride=stride)
    pz, py, px = padded_map.shape

    logits_sum = np.zeros((3, pz, py, px), dtype=np.float32)
    mc_sum = np.zeros((pz, py, px), dtype=np.float32)
    weight_sum = np.zeros((pz, py, px), dtype=np.float32)

    starts_z = list(_sliding_starts(pz, box_size, stride))
    starts_y = list(_sliding_starts(py, box_size, stride))
    starts_x = list(_sliding_starts(px, box_size, stride))
    total_tiles = len(starts_z) * len(starts_y) * len(starts_x)
    print(f"# [PredExp] number of boxes: {total_tiles} ({len(starts_z)}x{len(starts_y)}x{len(starts_x)})")

    batch_chunks: list[np.ndarray] = []
    batch_pos: list[tuple[int, int, int]] = []

    def flush_batch() -> None:
        if not batch_chunks:
            return
        x = torch.from_numpy(np.stack(batch_chunks, axis=0)).unsqueeze(1).to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            out = model(x)
            logits = out["class_logits"].detach().cpu().numpy().astype(np.float32, copy=False)
            mc = out["mc"].squeeze(1).detach().cpu().numpy().astype(np.float32, copy=False)
        for idx, (z0, y0, x0) in enumerate(batch_pos):
            logits_sum[:, z0 : z0 + box_size, y0 : y0 + box_size, x0 : x0 + box_size] += logits[idx]
            mc_sum[z0 : z0 + box_size, y0 : y0 + box_size, x0 : x0 + box_size] += mc[idx]
            weight_sum[z0 : z0 + box_size, y0 : y0 + box_size, x0 : x0 + box_size] += 1.0
        batch_chunks.clear()
        batch_pos.clear()

    for z0 in starts_z:
        for y0 in starts_y:
            for x0 in starts_x:
                batch_chunks.append(padded_map[z0 : z0 + box_size, y0 : y0 + box_size, x0 : x0 + box_size])
                batch_pos.append((z0, y0, x0))
                if len(batch_chunks) >= batch_size:
                    flush_batch()
    flush_batch()

    logits_avg = logits_sum / np.clip(weight_sum[None, ...], a_min=1e-6, a_max=None)
    mc_avg = mc_sum / np.clip(weight_sum, a_min=1e-6, a_max=None)

    class_idx = np.argmax(logits_avg, axis=0).astype(np.float32, copy=False)
    z, y, x = original_shape
    z0, y0, x0 = crop_start
    return (
        mc_avg[z0 : z0 + z, y0 : y0 + y, x0 : x0 + x].astype(np.float32, copy=False),
        class_idx[z0 : z0 + z, y0 : y0 + y, x0 : x0 + x],
    )


def _make_gaussian_weight_kernel(
    box_size: int,
    *,
    min_weight: float = 1.0,
    max_weight: float = 3.0,
    sigma_scale: float = 0.5,
) -> np.ndarray:
    if sigma_scale <= 0:
        raise ValueError("sigma_scale must be positive")
    if max_weight <= min_weight:
        raise ValueError("max_weight must be greater than min_weight")
    coords = np.linspace(-1.0, 1.0, box_size, dtype=np.float32)
    z, y, x = np.meshgrid(coords, coords, coords, indexing="ij")
    radius2 = x * x + y * y + z * z
    kernel = np.exp(-0.5 * radius2 / (sigma_scale * sigma_scale)).astype(np.float32)
    kmin = float(kernel.min())
    kmax = float(kernel.max())
    if kmax == kmin:
        return np.full((box_size, box_size, box_size), max_weight, dtype=np.float32)
    kernel = (kernel - kmin) / (kmax - kmin)
    kernel = kernel * (max_weight - min_weight) + min_weight
    return kernel.astype(np.float32, copy=False)


def _validate_assembly_args(args) -> None:
    blend_mode = str(getattr(args, "pred_assembly_mode", "gaussian")).strip().lower()
    stride = int(args.stride)
    box_size = int(args.box_size)
    sigma_scale = float(getattr(args, "pred_gaussian_sigma_scale", 0.5))
    retain_size = int(getattr(args, "pred_retain_size", 58))

    if blend_mode not in {"mean", "gaussian", "retain"}:
        raise ValueError(f"Unknown prediction assembly mode: {blend_mode}")
    if sigma_scale <= 0.0:
        raise ValueError("--pred_gaussian_sigma_scale must be positive")
    if not (1 <= retain_size <= box_size):
        raise ValueError(f"--pred_retain_size must be in the range [1, {box_size}]")
    if (box_size - retain_size) % 2 != 0:
        raise ValueError("--pred_retain_size must have the same parity as pred_box_size")
    min_retain = min_retain_size_for_stride(box_size, stride)
    if retain_size < min_retain:
        raise ValueError(
            f"--pred_retain_size={retain_size} is too small for --pred_stride={stride}; "
            f"it must be >= {min_retain}"
        )


def _build_weight_kernel(args) -> np.ndarray | None:
    blend_mode = str(getattr(args, "pred_assembly_mode", "gaussian")).strip().lower()
    box_size = int(args.box_size)
    if blend_mode == "mean":
        print("# [PredExp] assembly mode: mean")
        return None
    if blend_mode == "gaussian":
        sigma_scale = float(getattr(args, "pred_gaussian_sigma_scale", 0.5))
        print(
            "# [PredExp] assembly mode: gaussian "
            f"(weight range [1, 3], sigma_scale={sigma_scale})"
        )
        return _make_gaussian_weight_kernel(
            box_size,
            min_weight=1.0,
            max_weight=3.0,
            sigma_scale=sigma_scale,
        )
    retain_size = int(getattr(args, "pred_retain_size", 58))
    print(
        "# [PredExp] assembly mode: retain "
        f"(retain_size={retain_size}, edge_trim={(box_size - retain_size) // 2})"
    )
    kernel = np.zeros((box_size, box_size, box_size), dtype=np.float32)
    margin = (box_size - retain_size) // 2
    kernel[
        margin : margin + retain_size,
        margin : margin + retain_size,
        margin : margin + retain_size,
    ] = 1.0
    return kernel


def _inference_full_map_blend(model, exp_map_zyx: np.ndarray, box_size: int, stride: int, batch_size: int, device, weight_kernel):
    import torch

    padded_map, original_shape, crop_start = _pad_map_for_tiling(exp_map_zyx, box_size=box_size, stride=stride)
    pz, py, px = padded_map.shape

    logits_sum = np.zeros((3, pz, py, px), dtype=np.float32)
    mc_sum = np.zeros((pz, py, px), dtype=np.float32)
    weight_sum = np.zeros((pz, py, px), dtype=np.float32)

    starts_z = list(_sliding_starts(pz, box_size, stride))
    starts_y = list(_sliding_starts(py, box_size, stride))
    starts_x = list(_sliding_starts(px, box_size, stride))
    total_tiles = len(starts_z) * len(starts_y) * len(starts_x)
    print(f"# [PredExp] number of boxes: {total_tiles} ({len(starts_z)}x{len(starts_y)}x{len(starts_x)})")

    batch_chunks: list[np.ndarray] = []
    batch_pos: list[tuple[int, int, int]] = []

    def flush_batch() -> None:
        if not batch_chunks:
            return
        x = torch.from_numpy(np.stack(batch_chunks, axis=0)).unsqueeze(1).to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            out = model(x)
            logits = out["class_logits"].detach().cpu().numpy().astype(np.float32, copy=False)
            mc = out["mc"].squeeze(1).detach().cpu().numpy().astype(np.float32, copy=False)
        for idx, (z0, y0, x0) in enumerate(batch_pos):
            target = (
                slice(z0, z0 + box_size),
                slice(y0, y0 + box_size),
                slice(x0, x0 + box_size),
            )
            if weight_kernel is None:
                logits_sum[:, target[0], target[1], target[2]] += logits[idx]
                mc_sum[target] += mc[idx]
                weight_sum[target] += 1.0
            else:
                logits_sum[:, target[0], target[1], target[2]] += logits[idx] * weight_kernel[None, ...]
                mc_sum[target] += mc[idx] * weight_kernel
                weight_sum[target] += weight_kernel
        batch_chunks.clear()
        batch_pos.clear()

    for z0 in starts_z:
        for y0 in starts_y:
            for x0 in starts_x:
                batch_chunks.append(padded_map[z0 : z0 + box_size, y0 : y0 + box_size, x0 : x0 + box_size])
                batch_pos.append((z0, y0, x0))
                if len(batch_chunks) >= batch_size:
                    flush_batch()
    flush_batch()

    logits_avg = logits_sum / np.clip(weight_sum[None, ...], a_min=1e-6, a_max=None)
    mc_avg = mc_sum / np.clip(weight_sum, a_min=1e-6, a_max=None)
    class_idx = np.argmax(logits_avg, axis=0).astype(np.float32, copy=False)
    z, y, x = original_shape
    z0, y0, x0 = crop_start
    return (
        mc_avg[z0 : z0 + z, y0 : y0 + y, x0 : x0 + x].astype(np.float32, copy=False),
        class_idx[z0 : z0 + z, y0 : y0 + y, x0 : x0 + x],
    )


def main(args):
    _, time0 = get_timestamp()

    try:
        import torch
    except Exception as exc:
        raise PredictorNotReadyError("torch is required for exp-map prediction") from exc

    out_dir = str(Path(args.out_dir).resolve())
    os.makedirs(out_dir, exist_ok=True)

    from emalign.utils.model_checkpoint import ModelCheckpointNotFoundError, resolve_model_checkpoint

    try:
        model_path = str(resolve_model_checkpoint(args.model_path))
    except ModelCheckpointNotFoundError as exc:
        raise PredictorNotReadyError(str(exc)) from exc

    in_map = str(Path(args.input_map).expanduser().resolve())
    if not os.path.exists(in_map):
        raise FileNotFoundError(f"Input exp map does not exist: {in_map}")

    payload = _load_checkpoint_payload(model_path)
    requires_cuda = _checkpoint_requires_cuda(payload)

    use_cpu = bool(getattr(args, "use_cpu", False))
    gpu = str(getattr(args, "gpu", getattr(args, "device", "0"))).strip()
    if use_cpu:
        if requires_cuda:
            raise PredictorNotReadyError(
                "The requested checkpoint is Mamba-based, so exp-map deep prediction cannot run with "
                "`--use_cpu`. Please rerun with the default GPU path (`--gpu 0`) or switch to a "
                "CPU-compatible non-Mamba checkpoint."
            )
        device = torch.device("cpu")
    else:
        if str(gpu).lower() in {"", "none", "cpu"}:
            raise PredictorNotReadyError(
                "exp-map deep prediction now defaults to GPU execution. Please keep `--gpu 0` "
                "(or another CUDA device id), or explicitly pass `--use_cpu` for a CPU-compatible checkpoint."
            )
        if not torch.cuda.is_available():
            if requires_cuda:
                raise PredictorNotReadyError(
                    "The requested checkpoint is Mamba-based and requires CUDA, but `torch.cuda.is_available()` "
                    "is False in the current environment. Please verify the CUDA-enabled PyTorch installation and "
                    "rerun with the default GPU path (`--gpu 0`)."
                )
            raise PredictorNotReadyError(
                "exp-map deep prediction now defaults to GPU execution, but no usable CUDA device was found. "
                "Rerun after fixing CUDA, or pass `--use_cpu` with a CPU-compatible checkpoint."
            )

        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        device = torch.device("cuda")

    print(f"# [PredExp] device={device}")
    print("# [PredExp] model_name=bimcunet")
    print(f"# [PredExp] model={model_path}")
    print(f"# [PredExp] input_map={in_map}")

    model = _load_model(payload=payload, device=device)
    exp_map, voxel_size, nxyzstart = parse_and_shift_mrc(
        mrc_path=in_map, ignore_nxyzstart=args.ignore_nxyzstart, apix=args.apix, verbose=True
    )
    exp_norm = _normalize_exp_map(exp_map, percentile=float(args.exp_percentile))
    _validate_assembly_args(args)
    weight_kernel = _build_weight_kernel(args)
    pred_mc, pred_class = _inference_full_map_blend(
        model=model,
        exp_map_zyx=exp_norm,
        box_size=int(args.box_size),
        stride=int(args.stride),
        batch_size=int(args.batch_size),
        device=device,
        weight_kernel=weight_kernel,
    )
    assembly_mode = str(getattr(args, "pred_assembly_mode", "gaussian")).strip().lower()

    contour = float(args.contour)
    if contour > 0.0:
        mask = (exp_map > contour).astype(np.float32, copy=False)
        pred_mc = (pred_mc * mask).astype(np.float32, copy=False)
        pred_class = np.where(mask > 0.0, pred_class, 0.0).astype(np.float32, copy=False)

    mc_out = str(Path(out_dir) / "mc_pred.mrc")
    class_out = str(Path(out_dir) / "class_pred.mrc")

    write_mrc(mc_out, pred_mc.astype(np.float32, copy=False), voxel_size, nxyzstart=nxyzstart)
    write_mrc(class_out, pred_class.astype(np.float32, copy=False), voxel_size, nxyzstart=nxyzstart)

    if device.type == "cuda":
        torch.cuda.empty_cache()

    _, time1 = get_timestamp()
    print(f"# [PredExp] Prediction time consumption {time1 - time0:.6f} s")

    return {
        "backend": "torch-cuda" if device.type == "cuda" else "cpu",
        "output_mc_map": str(Path(mc_out).resolve()),
        "output_class_map": str(Path(class_out).resolve()),
        "n_voxels": int(np.prod(pred_mc.shape)),
        "assembly_mode": assembly_mode,
        "model_name": "bimcunet",
    }


def get_args(parser):
    parser.add_argument("--input_map", "-i", type=str, required=True, help="Input experimental density map; required")
    parser.add_argument("--out_dir", "-o", type=str, required=True, help="Output directory; required")
    parser.add_argument(
        "--model_path",
        "--model_weight",
        "-mp",
        "-pmw",
        dest="model_path",
        type=str,
        default="bimcunet.pt",
        help=(
            "BiMCUNet joint exp->(mc,class) checkpoint. Default auto-discovers "
            "bimcunet.pt under emalign/model_weights/."
        ),
    )
    parser.add_argument(
        "--batch_size",
        "--pred_batch_size",
        "-b",
        "-ppbs",
        dest="batch_size",
        type=int,
        default=8,
        help="Inference batch size; default: 8 (same as emalign run --pred_batch_size).",
    )
    parser.add_argument(
        "--stride",
        "--pred_stride",
        "-s",
        "-pps",
        dest="stride",
        type=int,
        default=32,
        help="Sliding window stride; default: 32 (same as emalign run --pred_stride).",
    )
    parser.add_argument(
        "--box_size",
        "--pred_box_size",
        "-ppb",
        dest="box_size",
        type=int,
        default=64,
        help="Sliding window box size; default: 64 (same as emalign run --pred_box_size).",
    )
    parser.add_argument(
        "--exp_percentile",
        "--pred_exp_percentile",
        "-ppe",
        dest="exp_percentile",
        type=float,
        default=99.999,
        help="Percentile for exp clipping; default: 99.999",
    )
    parser.add_argument(
        "--contour",
        "--pred_contour",
        "-ppc",
        dest="contour",
        type=float,
        default=1e-6,
        help="Mask contour threshold; default: 1e-6",
    )
    parser.add_argument(
        "--pred_assembly_mode",
        "--assembly_mode",
        dest="pred_assembly_mode",
        choices=["mean", "gaussian", "retain"],
        default="gaussian",
        help="Patch assembly mode for exp-map prediction; choices: mean|gaussian|retain; default: gaussian",
    )
    parser.add_argument(
        "--pred_gaussian_sigma_scale",
        type=float,
        default=0.5,
        help="Gaussian sigma scale for assembly when --pred_assembly_mode=gaussian; default: 0.5",
    )
    parser.add_argument(
        "--pred_retain_size",
        type=int,
        default=58,
        help="Centered retain region size when --pred_assembly_mode=retain; default: 58",
    )
    parser.add_argument("--apix", "-ba", type=float, default=1.0, help="Target voxel size in Angstrom for map resampling before prediction; default: 1.0")
    parser.add_argument("--ignore_nxyzstart", action="store_true", default=False, help="Ignore nxyzstart in mrc file; default: False")
    parser.add_argument("--gpu", "-bg", type=str, default="0", help="CUDA device id; default: 0")
    parser.add_argument("--use_cpu", action="store_true", default=False, help="Force CPU mode for CPU-compatible checkpoints. The current Mamba checkpoint still requires GPU; default: False")
    return parser


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    a = get_args(p).parse_args()
    main(a)
