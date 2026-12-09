"""Batch map overlap scoring with optional Numba CUDA acceleration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from emmatch.pipeline.map_pose_rerank import (
    _MapGrid,
    _MIN_VALID_SAMPLES,
    _map_overlap_score,
    _trilinear_sample,
)
from emmatch.pipeline.transforms import RigidTransform


_DENSITY_PERCENTILE = 25.0
_CUDA_BATCH_SIZE = 256


def cuda_available() -> bool:
    try:
        from numba import cuda

        return bool(cuda.is_available())
    except Exception:
        return False


def batch_euler_deg_to_rotations(euler_deg: np.ndarray) -> np.ndarray:
    rad = np.deg2rad(np.asarray(euler_deg, dtype=np.float64).reshape(-1, 3))
    phi, the, psi = rad[:, 0], rad[:, 1], rad[:, 2]
    cpsi, spsi = np.cos(psi), np.sin(psi)
    cthe, sthe = np.cos(the), np.sin(the)
    cphi, sphi = np.cos(phi), np.sin(phi)

    rots = np.empty((rad.shape[0], 3, 3), dtype=np.float64)
    rots[:, 0, 0] = cpsi * cphi - cthe * sphi * spsi
    rots[:, 0, 1] = cpsi * sphi + cthe * cphi * spsi
    rots[:, 0, 2] = spsi * sthe
    rots[:, 1, 0] = -spsi * cphi - cthe * sphi * cpsi
    rots[:, 1, 1] = -spsi * sphi + cthe * cphi * cpsi
    rots[:, 1, 2] = cpsi * sthe
    rots[:, 2, 0] = sthe * sphi
    rots[:, 2, 1] = -sthe * cphi
    rots[:, 2, 2] = cthe
    return rots


def batch_centroid_translations(
    rotations: np.ndarray,
    *,
    fixed_centroid: np.ndarray,
    moving_centroid: np.ndarray,
) -> np.ndarray:
    cf = np.asarray(fixed_centroid, dtype=np.float64).reshape(3)
    cm = np.asarray(moving_centroid, dtype=np.float64).reshape(3)
    rot_cm = np.einsum("nij,j->ni", np.asarray(rotations, dtype=np.float64), cm)
    return cf[None, :] - rot_cm


def batch_euler_centroid_transforms(
    euler_deg: np.ndarray,
    *,
    fixed_centroid: np.ndarray,
    moving_centroid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rotations = batch_euler_deg_to_rotations(euler_deg)
    translations = batch_centroid_translations(
        rotations,
        fixed_centroid=fixed_centroid,
        moving_centroid=moving_centroid,
    )
    return rotations, translations


def batch_pivot_translations(
    baseline_tf: RigidTransform,
    rotations: np.ndarray,
    pivot: np.ndarray,
) -> np.ndarray:
    """Keep the moving pivot fixed in the fixed frame when rotation changes."""
    r0 = np.asarray(baseline_tf.rotation, dtype=np.float64).reshape(3, 3)
    t0 = np.asarray(baseline_tf.translation, dtype=np.float64).reshape(3)
    c = np.asarray(pivot, dtype=np.float64).reshape(3)
    r0c = r0 @ c
    rot_cm = np.einsum("nij,j->ni", np.asarray(rotations, dtype=np.float64), c)
    return t0[None, :] + r0c[None, :] - rot_cm


def batch_euler_pivot_transforms(
    euler_deg: np.ndarray,
    *,
    baseline_tf: RigidTransform,
    pivot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rotations = batch_euler_deg_to_rotations(euler_deg)
    translations = batch_pivot_translations(baseline_tf, rotations, pivot)
    return rotations, translations


def pivot_translation_for_rotation(
    baseline_tf: RigidTransform,
    rotation: np.ndarray,
    pivot: np.ndarray,
) -> np.ndarray:
    return batch_pivot_translations(
        baseline_tf,
        np.asarray(rotation, dtype=np.float64).reshape(1, 3, 3),
        pivot,
    ).reshape(3)

@dataclass
class _SampleTemplate:
    pos_in: np.ndarray
    fixed_in: np.ndarray
    pos_out: np.ndarray
    n_in: int
    n_out: int


def _build_sample_template(
    fixed: _MapGrid,
    *,
    sample_stride: int,
    density_percentile: float,
) -> _SampleTemplate:
    stride = max(1, int(sample_stride))
    nz, ny, nx = fixed.data.shape
    iz_idx = np.arange(0, nz, stride, dtype=np.int64)
    iy_idx = np.arange(0, ny, stride, dtype=np.int64)
    ix_idx = np.arange(0, nx, stride, dtype=np.int64)
    zz, yy, xx = np.meshgrid(iz_idx, iy_idx, ix_idx, indexing="ij")
    fixed_vals = fixed.data[zz, yy, xx].astype(np.float64)

    pos = fixed.origin[None, None, None, :] + (
        fixed.nstart[None, None, None, :] + np.stack([xx, yy, zz], axis=-1)
    ) * fixed.vsize
    pos_flat = pos.reshape(-1, 3)
    fixed_flat = fixed_vals.reshape(-1)

    pos_threshold = (
        float(np.percentile(fixed_flat[fixed_flat > 0.0], density_percentile))
        if np.any(fixed_flat > 0.0)
        else 0.0
    )
    use = fixed_flat >= pos_threshold
    if not np.any(use):
        return _SampleTemplate(
            pos_in=np.empty((0, 3), dtype=np.float64),
            fixed_in=np.empty((0,), dtype=np.float64),
            pos_out=np.empty((0, 3), dtype=np.float64),
            n_in=0,
            n_out=0,
        )

    pos_in = pos_flat[use].astype(np.float64, copy=False)
    fixed_in = fixed_flat[use].astype(np.float64, copy=False)
    pos_out = pos_flat[~use].astype(np.float64, copy=False)
    return _SampleTemplate(
        pos_in=pos_in,
        fixed_in=fixed_in,
        pos_out=pos_out,
        n_in=int(pos_in.shape[0]),
        n_out=int(pos_out.shape[0]),
    )


class MapOverlapBatchScorer:
    """Score many rigid transforms against one fixed/moving map pair."""

    def __init__(
        self,
        fixed: _MapGrid,
        moving: _MapGrid,
        *,
        sample_stride: int = 4,
        density_percentile: float = _DENSITY_PERCENTILE,
        outside_penalty: float = 1.0,
        use_cuda: bool = True,
    ) -> None:
        self.fixed = fixed
        self.moving = moving
        self.outside_penalty = float(outside_penalty)
        self.density_percentile = float(density_percentile)
        self.sample_stride = max(1, int(sample_stride))
        self.template = _build_sample_template(
            fixed,
            sample_stride=sample_stride,
            density_percentile=density_percentile,
        )
        self._cuda_ready = False
        self._use_cuda = bool(use_cuda) and cuda_available() and self.template.n_in > 0
        if self._use_cuda:
            try:
                self._init_cuda()
                self._cuda_ready = True
            except Exception as exc:
                print(f"# [MapOverlapBatch] CUDA init failed, fallback to CPU: {exc}")
                self._cuda_ready = False

    @property
    def backend(self) -> str:
        return "numba_cuda" if self._cuda_ready else "cpu"

    def _init_cuda(self) -> None:
        from numba import cuda

        moving_data = np.ascontiguousarray(self.moving.data, dtype=np.float32)
        self._d_moving = cuda.to_device(moving_data)
        origin = np.asarray(self.moving.origin, dtype=np.float64)
        nstart = np.asarray(self.moving.nstart, dtype=np.float64)
        self._origin = origin
        self._nstart = nstart
        self._vsize = float(self.moving.vsize)
        self._nx = int(moving_data.shape[2])
        self._ny = int(moving_data.shape[1])
        self._nz = int(moving_data.shape[0])

        self._d_pos_in = cuda.to_device(np.ascontiguousarray(self.template.pos_in, dtype=np.float64))
        self._d_fixed_in = cuda.to_device(np.ascontiguousarray(self.template.fixed_in, dtype=np.float64))
        self._d_pos_out = cuda.to_device(np.ascontiguousarray(self.template.pos_out, dtype=np.float64))
        self._n_in = int(self.template.n_in)
        self._n_out = int(self.template.n_out)

    def _score_single_cpu(self, rotation: np.ndarray, translation: np.ndarray) -> float:
        return float(
            _map_overlap_score(
                self.fixed,
                self.moving,
                RigidTransform(
                    rotation=np.asarray(rotation, dtype=np.float64).reshape(3, 3),
                    translation=np.asarray(translation, dtype=np.float64).reshape(3),
                ),
                sample_stride=self.sample_stride,
                density_percentile=self.density_percentile,
                outside_penalty=self.outside_penalty,
            )
        )

    def score_batch(
        self,
        rotations: np.ndarray,
        translations: np.ndarray,
    ) -> np.ndarray:
        rotations = np.asarray(rotations, dtype=np.float64)
        translations = np.asarray(translations, dtype=np.float64)
        if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
            raise ValueError(f"rotations must be (N,3,3), got {rotations.shape}")
        if translations.ndim != 2 or translations.shape[1] != 3:
            raise ValueError(f"translations must be (N,3), got {translations.shape}")
        n = int(rotations.shape[0])
        if n == 0:
            return np.empty((0,), dtype=np.float64)
        if translations.shape[0] != n:
            raise ValueError("rotations and translations batch size mismatch")
        if self.template.n_in == 0:
            return np.full((n,), -1.0, dtype=np.float64)

        if self._cuda_ready:
            out = np.empty((n,), dtype=np.float64)
            for start in range(0, n, _CUDA_BATCH_SIZE):
                end = min(n, start + _CUDA_BATCH_SIZE)
                out[start:end] = self._score_batch_cuda(rotations[start:end], translations[start:end])
            bad = (~np.isfinite(out)) | (out > 1.5) | (out < -5.0)
            if np.any(bad):
                for i in np.flatnonzero(bad):
                    out[i] = self._score_single_cpu(rotations[i], translations[i])
            return out
        return self._score_batch_cpu(rotations, translations)

    def _score_batch_cpu(self, rotations: np.ndarray, translations: np.ndarray) -> np.ndarray:
        out = np.empty((rotations.shape[0],), dtype=np.float64)
        for i in range(rotations.shape[0]):
            out[i] = self._score_single_cpu(rotations[i], translations[i])
        return out

    def _score_batch_cuda(self, rotations: np.ndarray, translations: np.ndarray) -> np.ndarray:
        from numba import cuda

        n = int(rotations.shape[0])
        d_rots = cuda.to_device(np.ascontiguousarray(rotations, dtype=np.float64))
        d_trans = cuda.to_device(np.ascontiguousarray(translations, dtype=np.float64))
        d_scores = cuda.device_array(n, dtype=np.float64)

        threads = 128
        blocks = n
        _batch_overlap_kernel[blocks, threads](
            self._d_moving,
            float(self._origin[0]),
            float(self._origin[1]),
            float(self._origin[2]),
            float(self._nstart[0]),
            float(self._nstart[1]),
            float(self._nstart[2]),
            self._vsize,
            self._nx,
            self._ny,
            self._nz,
            self._d_pos_in,
            self._d_fixed_in,
            self._n_in,
            self._d_pos_out,
            self._n_out,
            d_rots,
            d_trans,
            d_scores,
            self.outside_penalty,
        )
        return d_scores.copy_to_host()


try:
    from numba import cuda, float64

    @cuda.jit(device=True)
    def _device_trilinear(
        moving, px, py, pz, origin0, origin1, origin2, nstart0, nstart1, nstart2, vsize, nx, ny, nz
    ):
        fx = (px - origin0) / vsize - nstart0
        fy = (py - origin1) / vsize - nstart1
        fz = (pz - origin2) / vsize - nstart2
        if fx <= 0.0 or fx >= nx - 1 or fy <= 0.0 or fy >= ny - 1 or fz <= 0.0 or fz >= nz - 1:
            return 0.0, 0

        x0 = int(fx)
        y0 = int(fy)
        z0 = int(fz)
        dx = fx - x0
        dy = fy - y0
        dz = fz - z0
        x1 = x0 + 1
        y1 = y0 + 1
        z1 = z0 + 1

        c000 = moving[z0, y0, x0]
        c100 = moving[z0, y0, x1]
        c010 = moving[z0, y1, x0]
        c110 = moving[z0, y1, x1]
        c001 = moving[z1, y0, x0]
        c101 = moving[z1, y0, x1]
        c011 = moving[z1, y1, x0]
        c111 = moving[z1, y1, x1]

        c00 = c000 * (1.0 - dx) + c100 * dx
        c01 = c001 * (1.0 - dx) + c101 * dx
        c10 = c010 * (1.0 - dx) + c110 * dx
        c11 = c011 * (1.0 - dx) + c111 * dx
        c0 = c00 * (1.0 - dy) + c10 * dy
        c1 = c01 * (1.0 - dy) + c11 * dy
        val = c0 * (1.0 - dz) + c1 * dz
        return val, 1

    @cuda.jit
    def _batch_overlap_kernel(
        moving,
        origin0,
        origin1,
        origin2,
        nstart0,
        nstart1,
        nstart2,
        vsize,
        nx,
        ny,
        nz,
        pos_in,
        fixed_in,
        n_in,
        pos_out,
        n_out,
        rotations,
        translations,
        scores,
        outside_penalty,
    ):
        tid = cuda.blockIdx.x
        if tid >= scores.shape[0]:
            return

        r11 = rotations[tid, 0, 0]
        r12 = rotations[tid, 0, 1]
        r13 = rotations[tid, 0, 2]
        r21 = rotations[tid, 1, 0]
        r22 = rotations[tid, 1, 1]
        r23 = rotations[tid, 1, 2]
        r31 = rotations[tid, 2, 0]
        r32 = rotations[tid, 2, 1]
        r33 = rotations[tid, 2, 2]
        t0 = translations[tid, 0]
        t1 = translations[tid, 1]
        t2 = translations[tid, 2]

        lane = cuda.threadIdx.x
        stride = cuda.blockDim.x

        acc_f = 0.0
        acc_m = 0.0
        acc_pos = 0.0
        acc_cnt = 0.0

        i = lane
        while i < n_in:
            px = pos_in[i, 0] - t0
            py = pos_in[i, 1] - t1
            pz = pos_in[i, 2] - t2
            mx = px * r11 + py * r21 + pz * r31
            my = px * r12 + py * r22 + pz * r32
            mz = px * r13 + py * r23 + pz * r33
            val, ok = _device_trilinear(
                moving, mx, my, mz, origin0, origin1, origin2, nstart0, nstart1, nstart2, vsize, nx, ny, nz
            )
            if ok == 1:
                acc_f += fixed_in[i]
                acc_m += val
                acc_cnt += 1.0
                if val > 0.0:
                    acc_pos += val
            i += stride

        sm_f = cuda.shared.array(128, dtype=float64)
        sm_m = cuda.shared.array(128, dtype=float64)
        sm_cnt = cuda.shared.array(128, dtype=float64)
        sm_pos = cuda.shared.array(128, dtype=float64)
        sm_out = cuda.shared.array(128, dtype=float64)
        sm_num = cuda.shared.array(128, dtype=float64)
        sm_df2 = cuda.shared.array(128, dtype=float64)
        sm_dm2 = cuda.shared.array(128, dtype=float64)

        sm_f[lane] = acc_f
        sm_m[lane] = acc_m
        sm_cnt[lane] = acc_cnt
        sm_pos[lane] = acc_pos
        sm_out[lane] = 0.0
        cuda.syncthreads()

        j = lane
        while j < n_out:
            px = pos_out[j, 0] - t0
            py = pos_out[j, 1] - t1
            pz = pos_out[j, 2] - t2
            mx = px * r11 + py * r21 + pz * r31
            my = px * r12 + py * r22 + pz * r32
            mz = px * r13 + py * r23 + pz * r33
            val, ok = _device_trilinear(
                moving, mx, my, mz, origin0, origin1, origin2, nstart0, nstart1, nstart2, vsize, nx, ny, nz
            )
            if ok == 1 and val > 0.0:
                sm_out[lane] += val
            j += stride
        cuda.syncthreads()

        offset = stride // 2
        while offset > 0:
            if lane < offset:
                sm_f[lane] += sm_f[lane + offset]
                sm_m[lane] += sm_m[lane + offset]
                sm_cnt[lane] += sm_cnt[lane + offset]
                sm_pos[lane] += sm_pos[lane + offset]
                sm_out[lane] += sm_out[lane + offset]
            cuda.syncthreads()
            offset //= 2

        if lane == 0:
            cnt = sm_cnt[0]
            if cnt < float(_MIN_VALID_SAMPLES):
                scores[tid] = -1.0
                return
        cuda.syncthreads()

        mean_f = sm_f[0] / sm_cnt[0] if sm_cnt[0] > 0.0 else 0.0
        mean_m = sm_m[0] / sm_cnt[0] if sm_cnt[0] > 0.0 else 0.0

        acc_num = 0.0
        acc_df2 = 0.0
        acc_dm2 = 0.0
        i = lane
        while i < n_in:
            px = pos_in[i, 0] - t0
            py = pos_in[i, 1] - t1
            pz = pos_in[i, 2] - t2
            mx = px * r11 + py * r21 + pz * r31
            my = px * r12 + py * r22 + pz * r32
            mz = px * r13 + py * r23 + pz * r33
            val, ok = _device_trilinear(
                moving, mx, my, mz, origin0, origin1, origin2, nstart0, nstart1, nstart2, vsize, nx, ny, nz
            )
            if ok == 1:
                fd = fixed_in[i] - mean_f
                md = val - mean_m
                acc_num += fd * md
                acc_df2 += fd * fd
                acc_dm2 += md * md
            i += stride

        sm_num[lane] = acc_num
        sm_df2[lane] = acc_df2
        sm_dm2[lane] = acc_dm2
        cuda.syncthreads()

        offset = stride // 2
        while offset > 0:
            if lane < offset:
                sm_num[lane] += sm_num[lane + offset]
                sm_df2[lane] += sm_df2[lane + offset]
                sm_dm2[lane] += sm_dm2[lane + offset]
            cuda.syncthreads()
            offset //= 2

        if lane == 0:
            cnt = sm_cnt[0]
            if cnt < float(_MIN_VALID_SAMPLES):
                scores[tid] = -1.0
                return
            denom = (sm_df2[0] * sm_dm2[0]) ** 0.5
            if denom <= 1e-12:
                scores[tid] = -1.0
                return
            cc = sm_num[0] / denom
            inside_mass = sm_pos[0] + 1e-8
            outside_mass = sm_out[0]
            scores[tid] = cc - outside_penalty * (outside_mass / inside_mass)

except ImportError:
    pass
