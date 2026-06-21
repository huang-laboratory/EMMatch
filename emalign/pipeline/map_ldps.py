from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from emalign.io.mrc_io import parse_and_shift_mrc
from emalign.io.structure_io import parse_ldps
from emalign.pipeline import prob_map_to_atom
from emalign.pipeline.ldps_io import LdpsData, load_ldps_pdb, write_ldps_pdb


@dataclass
class MapLdpsResult:
    ldps: LdpsData
    ldps_pdb: str


def apply_fortran_class_sign_flip_from_origrid(
    *,
    origrid: np.ndarray,
    member: np.ndarray,
    merged_densities: np.ndarray,
    class_map_path: str,
    resample_apix: float,
) -> np.ndarray:
    """Match meanshift_driver.f90 grid-level protein/nucleic voting and sign flip.

    ``origrid`` must be the post-shift grid indices (Fortran ``nint(gp)``), 0-based.
    """
    cmap_zyx, _voxel_size_xyz, _nxyzstart = parse_and_shift_mrc(
        class_map_path,
        ignore_nxyzstart=False,
        apix=float(resample_apix),
    )
    class_data = np.asarray(cmap_zyx.transpose(2, 1, 0), dtype=np.int32)
    grid_idx = np.asarray(origrid, dtype=np.int32).reshape(-1, 3)
    member = np.asarray(member, dtype=np.int32).reshape(-1)
    merged = np.asarray(merged_densities, dtype=np.float32).reshape(-1)
    n_ldp = int(merged.shape[0])
    count_p = np.zeros(n_ldp, dtype=np.int64)
    count_n = np.zeros(n_ldp, dtype=np.int64)
    shape = class_data.shape
    for i in range(grid_idx.shape[0]):
        ldp_idx = int(member[i])
        if ldp_idx < 0 or ldp_idx >= n_ldp:
            continue
        ix = int(grid_idx[i, 0])
        iy = int(grid_idx[i, 1])
        iz = int(grid_idx[i, 2])
        if ix < 0 or iy < 0 or iz < 0 or ix >= shape[0] or iy >= shape[1] or iz >= shape[2]:
            continue
        grid_val = int(class_data[ix, iy, iz])
        if grid_val == 1:
            count_p[ldp_idx] += 1
        elif grid_val == 2:
            count_n[ldp_idx] += 1
    signed = merged.copy()
    flip = np.where(count_p >= count_n, 1.0, -1.0).astype(np.float32)
    signed *= flip
    return signed


    radius_int = int(math.ceil(float(radius_vox)))
    axis = np.arange(-radius_int, radius_int + 1, dtype=np.int64)
    zz, yy, xx = np.meshgrid(axis, axis, axis, indexing="ij")
    offsets = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    keep = np.sum(offsets.astype(np.float32) ** 2, axis=1) <= float(radius_vox) ** 2
    return offsets[keep]


def _vote_labels_within_radius_torch(
    ldp_coords: np.ndarray,
    class_map_xyz: np.ndarray,
    nxyzstart: np.ndarray,
    apix_xyz: np.ndarray,
    vote_radius: float,
    batch_size: int,
) -> np.ndarray:
    def _looks_like_gpu_oom(exc: Exception) -> bool:
        msg = str(exc).lower()
        needles = (
            "out of memory",
            "cuda error",
            "cuda out of memory",
            "cuda_error_out_of_memory",
            "memory allocation",
        )
        return any(token in msg for token in needles)

    def _vote_labels_cpu() -> np.ndarray:
        if ldp_coords.size == 0:
            return np.zeros((0,), dtype=np.int32)

        apix_xyz_local = np.asarray(apix_xyz, dtype=np.float32).reshape(3)
        center = ldp_coords / apix_xyz_local[None, :] - nxyzstart.reshape(1, 3)
        radius_vox = float(vote_radius) / max(float(apix_xyz_local[0]), 1e-6)
        offsets = _build_offsets(radius_vox)
        shape = np.asarray(class_map_xyz.shape, dtype=np.int64)

        out = np.ones((center.shape[0],), dtype=np.int32)
        for i in range(center.shape[0]):
            c = center[i]
            lower = np.floor(c - radius_vox).astype(np.int64)
            neigh = lower[None, :] + offsets
            inside = np.all((neigh >= 0) & (neigh < shape[None, :]), axis=1)
            neigh = neigh[inside]
            if neigh.shape[0] == 0:
                cc = np.round(c).astype(np.int64)
                cc = np.minimum(np.maximum(cc, 0), shape - 1)
                out[i] = 2 if int(class_map_xyz[cc[0], cc[1], cc[2]]) == 2 else 1
                continue

            diff = c[None, :] - neigh.astype(np.float32)
            d2 = np.sum(diff * diff, axis=1)
            neigh = neigh[d2 <= float(radius_vox) ** 2]
            if neigh.shape[0] == 0:
                cc = np.round(c).astype(np.int64)
                cc = np.minimum(np.maximum(cc, 0), shape - 1)
                out[i] = 2 if int(class_map_xyz[cc[0], cc[1], cc[2]]) == 2 else 1
                continue

            vals = class_map_xyz[neigh[:, 0], neigh[:, 1], neigh[:, 2]]
            c1 = int(np.sum(vals == 1))
            c2 = int(np.sum(vals == 2))
            if c1 == 0 and c2 == 0:
                cc = np.round(c).astype(np.int64)
                cc = np.minimum(np.maximum(cc, 0), shape - 1)
                out[i] = 2 if int(class_map_xyz[cc[0], cc[1], cc[2]]) == 2 else 1
            else:
                out[i] = 2 if c2 > c1 else 1
        return out

    try:
        import torch
    except Exception:
        return _vote_labels_cpu()

    if not torch.cuda.is_available():
        return _vote_labels_cpu()

    if ldp_coords.size == 0:
        return np.zeros((0,), dtype=np.int32)

    apix_xyz = np.asarray(apix_xyz, dtype=np.float32).reshape(3)
    device = torch.device("cuda")
    cmap = torch.from_numpy(np.asarray(class_map_xyz, dtype=np.int16)).to(device=device, non_blocking=True)
    coords = torch.from_numpy(np.asarray(ldp_coords, dtype=np.float32)).to(device=device, non_blocking=True)
    nstart = torch.from_numpy(np.asarray(nxyzstart, dtype=np.float32).reshape(1, 3)).to(device=device)
    apix = torch.from_numpy(apix_xyz.reshape(1, 3)).to(device=device)
    center = coords / apix - nstart

    radius_vox = float(vote_radius) / max(float(apix_xyz[0]), 1e-6)
    offsets_np = _build_offsets(radius_vox)
    offsets = torch.from_numpy(offsets_np).to(device=device, dtype=torch.int64)
    shape_xyz = torch.tensor(class_map_xyz.shape, device=device, dtype=torch.int64)

    out = np.ones((coords.shape[0],), dtype=np.int32)
    batch_size = max(1, int(batch_size))

    with torch.no_grad():
        start = 0
        while start < coords.shape[0]:
            current_batch = min(batch_size, coords.shape[0] - start)
            try:
                end = start + current_batch
                center_batch = center[start:end]
                lower = torch.floor(center_batch - radius_vox).to(torch.int64)
                neigh = lower[:, None, :] + offsets[None, :, :]
                inside = ((neigh >= 0) & (neigh < shape_xyz.view(1, 1, 3))).all(dim=2)

                diff = center_batch[:, None, :] - neigh.to(torch.float32)
                d2 = torch.sum(diff * diff, dim=2)
                valid = inside & (d2 <= float(radius_vox) ** 2)

                nx = neigh[..., 0].clamp(0, int(class_map_xyz.shape[0] - 1))
                ny = neigh[..., 1].clamp(0, int(class_map_xyz.shape[1] - 1))
                nz = neigh[..., 2].clamp(0, int(class_map_xyz.shape[2] - 1))
                vals = cmap[nx, ny, nz]
                vals = torch.where(valid, vals, torch.zeros_like(vals))

                c1 = torch.sum(vals == 1, dim=1)
                c2 = torch.sum(vals == 2, dim=1)

                center_idx = torch.round(center_batch).to(torch.int64)
                cx = center_idx[:, 0].clamp(0, int(class_map_xyz.shape[0] - 1))
                cy = center_idx[:, 1].clamp(0, int(class_map_xyz.shape[1] - 1))
                cz = center_idx[:, 2].clamp(0, int(class_map_xyz.shape[2] - 1))
                center_val = cmap[cx, cy, cz]

                labels = torch.where(c2 > c1, 2, 1)
                no_vote = (c1 + c2) == 0
                labels = torch.where(no_vote & (center_val == 2), 2, labels)
                out[start:end] = labels.detach().cpu().numpy().astype(np.int32, copy=False)
                start = end
            except Exception as exc:
                if (not _looks_like_gpu_oom(exc)) or current_batch <= 1:
                    raise
                new_batch = max(1, current_batch // 2)
                print(
                    "# [LDPS] CUDA OOM during class voting; "
                    f"retry with smaller vote_batch_size={new_batch}."
                )
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                batch_size = new_batch

    return out


def assign_labels_to_existing_ldps(
    ldps_path: str,
    class_map_path: str | None,
    *,
    vote_radius: float,
    resample_apix: float,
    vote_batch_size: int,
) -> MapLdpsResult:
    ldps_path = str(Path(ldps_path).resolve())
    ldps = load_ldps_pdb(ldps_path, source=ldps_path, default_label=1)

    if ldps.n == 0 or class_map_path is None:
        return MapLdpsResult(ldps=ldps, ldps_pdb=ldps_path)

    cmap_zyx, voxel_size_xyz, nxyzstart = parse_and_shift_mrc(
        class_map_path,
        ignore_nxyzstart=False,
        apix=float(resample_apix),
    )
    class_map_xyz = np.asarray(cmap_zyx.transpose(2, 1, 0), dtype=np.float32)
    labels = _vote_labels_within_radius_torch(
        ldp_coords=ldps.coords,
        class_map_xyz=class_map_xyz,
        nxyzstart=np.asarray(nxyzstart, dtype=np.float32),
        apix_xyz=np.asarray(voxel_size_xyz, dtype=np.float32),
        vote_radius=float(vote_radius),
        batch_size=int(vote_batch_size),
    )
    keep = (labels == 1) | (labels == 2)
    if np.any(keep):
        ldps = LdpsData(
            coords=ldps.coords[keep],
            densities=ldps.densities[keep],
            labels=labels[keep],
            source=ldps.source,
        )
    else:
        ldps = LdpsData(
            coords=np.zeros((0, 3), dtype=np.float32),
            densities=np.zeros((0,), dtype=np.float32),
            labels=np.zeros((0,), dtype=np.int32),
            source=ldps.source,
        )
    write_ldps_pdb(ldps_path, ldps=ldps, ter_each=True)
    return MapLdpsResult(ldps=ldps, ldps_pdb=ldps_path)


def extract_ldps_from_maps(
    mc_map_path: str,
    class_map_path: str | None,
    out_dir: str,
    *,
    resolution: float,
    threshold: float,
    max_shift: float,
    merge_cut: float,
    density_cut: float,
    use_gpu: bool,
    vote_radius: float,
    resample_apix: float,
    num_threads: int,
    mean_shift_max_iter: int,
    vote_batch_size: int,
    ms_mode: str,
    merge_backend: str = "ckdtree",
) -> MapLdpsResult:
    out_dir = str(Path(out_dir).resolve())
    os.makedirs(out_dir, exist_ok=True)

    prob_args = argparse.Namespace(
        prob_map=str(mc_map_path),
        out_dir=out_dir,
        threshold=float(threshold),
        resolution=float(resolution),
        max_shift=float(max_shift),
        merge_cut=float(merge_cut),
        density_cut=float(density_cut),
        apix=float(resample_apix),
        num_threads=int(num_threads),
        use_gpu=bool(use_gpu),
        max_iter=int(mean_shift_max_iter),
        ms_mode=ms_mode,
        class_map=str(class_map_path) if class_map_path is not None else None,
        merge_backend=str(merge_backend),
    )
    stats = prob_map_to_atom.main(prob_args) or {}
    ldps_pdb_raw = str(Path(stats.get("output_path", str(Path(out_dir) / "mc.pdb"))).resolve())

    coords_3n, dens = parse_ldps(ldps_pdb_raw)
    coords = np.asarray(coords_3n.T, dtype=np.float32)
    dens = np.asarray(dens, dtype=np.float32)
    labels = np.ones((coords.shape[0],), dtype=np.int32) if coords.shape[0] > 0 else np.zeros((0,), dtype=np.int32)

    ldps = LdpsData(coords=coords, densities=dens, labels=labels, source=str(mc_map_path))
    ldps_pdb = write_ldps_pdb(str(Path(out_dir) / "ldps.pdb"), ldps=ldps, ter_each=True)
    return MapLdpsResult(ldps=ldps, ldps_pdb=ldps_pdb)


# keep local import scoped after function annotations to avoid global dependency cycles
import argparse  # noqa: E402
