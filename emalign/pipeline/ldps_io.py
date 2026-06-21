from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from emalign.io.structure_io import parse_ldps


PDB_MAX_ATOM_SERIAL = 99999
PDB_MAX_RESSEQ = 9999


@dataclass
class LdpsData:
    coords: np.ndarray  # (N,3), Angstrom
    densities: np.ndarray  # (N,)
    labels: np.ndarray  # (N,), 1/2
    source: str

    def __post_init__(self) -> None:
        self.coords = np.asarray(self.coords, dtype=np.float32).reshape(-1, 3)
        self.densities = np.asarray(self.densities, dtype=np.float32).reshape(-1)
        self.labels = np.asarray(self.labels, dtype=np.int32).reshape(-1)
        if self.coords.shape[0] != self.densities.shape[0] or self.coords.shape[0] != self.labels.shape[0]:
            raise ValueError(
                f"LDPS shape mismatch: coords={self.coords.shape}, dens={self.densities.shape}, labels={self.labels.shape}"
            )

    @property
    def n(self) -> int:
        return int(self.coords.shape[0])

    def bbox_centroid(self) -> np.ndarray:
        """Bounding-box midpoint of LDPS coordinates (jchen RotTmatrix pivot convention)."""
        if self.n == 0:
            raise ValueError("Cannot compute bbox centroid for empty LDPS")
        lo = self.coords.min(axis=0)
        hi = self.coords.max(axis=0)
        return ((lo + hi) / 2.0).astype(np.float64)


def detect_file_type(path: str) -> str:
    lower = str(path).lower()
    if lower.endswith(".pdb"):
        return "pdb"
    if lower.endswith(".cif") or lower.endswith(".mmcif"):
        return "cif"
    if lower.endswith(".npz"):
        return "npz"
    if lower.endswith(".mrc") or lower.endswith(".map"):
        return "mrc"
    raise ValueError(f"Unsupported file type: {path}")


def write_ldps_npz(path: str, ldps: LdpsData) -> str:
    out = str(Path(path).resolve())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, coords=ldps.coords, densities=ldps.densities, labels=ldps.labels, source=ldps.source)
    return out


def load_ldps_npz(path: str) -> LdpsData:
    payload = np.load(path)
    source = str(payload["source"]) if "source" in payload.files else str(path)
    return LdpsData(
        coords=payload["coords"],
        densities=payload["densities"],
        labels=payload["labels"],
        source=source,
    )


def load_ldps_pdb(path: str, source: str | None = None, default_label: int = 1) -> LdpsData:
    coords_3n, dens = parse_ldps(path)
    coords = np.asarray(coords_3n.T, dtype=np.float32)
    dens = np.asarray(dens, dtype=np.float32)
    labels = np.full((coords.shape[0],), int(default_label), dtype=np.int32)
    return LdpsData(
        coords=coords,
        densities=dens,
        labels=labels,
        source=str(source or path),
    )


def _format_pdb_atom_line(
    serial: int,
    atom_name: str,
    res_name: str,
    chain_id: str,
    res_seq: int,
    x: float,
    y: float,
    z: float,
    occupancy: float,
    bfactor: float,
    element: str,
) -> str:
    return (
        f"ATOM  {serial:5d} {atom_name:>4s} {res_name:>3s} {chain_id:1s}{res_seq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bfactor:6.2f}          {element:>2s}"
    )


def write_ldps_pdb(path: str, ldps: LdpsData, ter_each: bool = True) -> str:
    out = str(Path(path).resolve())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        serial = 1
        for i in range(ldps.n):
            xyz = ldps.coords[i]
            lbl = int(ldps.labels[i])
            atom_name = "CA" if lbl == 1 else "P"
            res_name = "ALA" if lbl == 1 else "A"
            line = _format_pdb_atom_line(
                serial=min(max(serial, 1), PDB_MAX_ATOM_SERIAL),
                atom_name=atom_name,
                res_name=res_name,
                chain_id="A",
                res_seq=min(max(i + 1, 1), PDB_MAX_RESSEQ),
                x=float(xyz[0]),
                y=float(xyz[1]),
                z=float(xyz[2]),
                occupancy=float(lbl),
                bfactor=float(ldps.densities[i]),
                element=("C" if lbl == 1 else "P"),
            )
            handle.write(line + "\n")
            serial += 1
            if ter_each:
                handle.write("TER\n")
        handle.write("END\n")
    return out
