from __future__ import annotations

import argparse
import itertools
import math
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


PROTEIN_BACKBONE = {"N", "CA", "C"}
DNA_RNA_BACKBONE = {"P", "O5'", "C5'", "C4'", "C3'", "O3'"}
BACKBONE = PROTEIN_BACKBONE | DNA_RNA_BACKBONE
# MM-align++ / US-align per-residue representative atoms (protein CA, nucleic C3').
NUCLEIC_REPRESENTATIVE_ORDER = ("C3'", "C3*", "C4'", "P")
KABSCH_COMPAT_TOL = 1.0
KABSCH_REJECT_TOL = 10.0
CHAIN_OFFSET_PAD = 4
CHAIN_LENGTH_SOFT_PENALTY = 0.5
SYMMETRY_MAX_GROUP_PERMUTATIONS = 720
SYMMETRY_MAX_JOINT_COMBINATIONS = 100000
POSE_EQUIV_DIRECT_CUTOFF = 10.0
POSE_EQUIV_KABSCH_CUTOFF = 2.0
POSE_EQUIV_GAP_CUTOFF = 5.0


@dataclass
class AtomRecord:
    key: tuple[str, str, int, str, str]
    coord: np.ndarray
    atom_name: str
    element: str
    resname: str


@dataclass
class ChainAtomGroup:
    chain_id: str
    records: list[AtomRecord]

    @property
    def signature(self) -> tuple[object, ...]:
        atom_hist = tuple(sorted(Counter(a.atom_name for a in self.records).items()))
        residue_hist = tuple(sorted(Counter(a.resname for a in self.records).items()))
        return (
            len(self.records),
            len({(a.key[1], a.key[2], a.key[3]) for a in self.records}),
            atom_hist,
            residue_hist,
        )


def _detect_fmt(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext in {".cif", ".mmcif"}:
        return "cif"
    if ext == ".pdb":
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as handle:
                for _ in range(32):
                    line = handle.readline()
                    if not line:
                        break
                    stripped = line.strip()
                    if not stripped:
                        continue
                    low = stripped.lower()
                    if low.startswith("data_") or low.startswith("loop_") or low.startswith("_atom_site."):
                        return "cif"
                    if stripped.startswith(("ATOM", "HETATM", "MODEL", "HEADER", "REMARK")):
                        return "pdb"
        except Exception:
            return "pdb"
        return "pdb"
    raise ValueError(f"Unsupported structure format: {path}")


def _parse_structure_atoms(path: str) -> list[AtomRecord]:
    from Bio.PDB import MMCIFParser, PDBParser

    fmt = _detect_fmt(path)
    parser = PDBParser(QUIET=True) if fmt == "pdb" else MMCIFParser(QUIET=True)
    structure = parser.get_structure("st", path)

    atoms: list[AtomRecord] = []
    for atom in structure.get_atoms():
        parent = atom.get_parent()
        chain = parent.get_parent()
        resid = parent.get_id()
        chain_id = str(chain.id).strip()
        het_flag = str(resid[0]).strip()
        resseq = int(resid[1])
        icode = str(resid[2]).strip()
        atom_name = str(atom.get_name()).strip()
        key = (chain_id, het_flag, resseq, icode, atom_name)
        element = str(getattr(atom, "element", "")).strip().upper()
        atoms.append(
            AtomRecord(
                key=key,
                coord=np.asarray(atom.coord, dtype=np.float64).reshape(3),
                atom_name=atom_name,
                element=element,
                resname=str(parent.get_resname()).strip().upper(),
            )
        )
    return atoms


def _normalize_atom_name(name: str) -> str:
    return str(name).strip().replace('"', "")


def _is_standard_polymer_residue(het_flag: str) -> bool:
    """PDB uses ' '; some mmCIF exports (e.g. MMalign) use empty string."""
    return str(het_flag).strip() in {"", " "}


def _pick_representative_atom(residue_atoms: list[AtomRecord]) -> AtomRecord | None:
    """One atom per residue: CA (protein) or C3' (nucleic), MM-align++/US-align convention."""
    by_name = {_normalize_atom_name(a.atom_name): a for a in residue_atoms}
    if "CA" in by_name:
        return by_name["CA"]
    for name in NUCLEIC_REPRESENTATIVE_ORDER:
        if name in by_name:
            return by_name[name]
    return None


def _filter_atoms_single(atoms: list[AtomRecord], include_hydrogen: bool) -> list[AtomRecord]:
    groups: OrderedDict[tuple[str, str, int, str], list[AtomRecord]] = OrderedDict()
    for atom in atoms:
        if not include_hydrogen and atom.element == "H":
            continue
        if not _is_standard_polymer_residue(atom.key[1]):
            continue
        residue_key = atom.key[:4]
        groups.setdefault(residue_key, []).append(atom)
    out: list[AtomRecord] = []
    for residue_atoms in groups.values():
        rep = _pick_representative_atom(residue_atoms)
        if rep is not None:
            out.append(rep)
    return out


def _filter_atoms(atoms: list[AtomRecord], atom_scope: str, include_hydrogen: bool) -> list[AtomRecord]:
    scope = str(atom_scope).lower()
    if scope == "ca":
        scope = "single"
    if scope == "single":
        return _filter_atoms_single(atoms, include_hydrogen=include_hydrogen)

    out: list[AtomRecord] = []
    for a in atoms:
        if not include_hydrogen and a.element == "H":
            continue
        if scope == "all":
            out.append(a)
            continue
        if scope == "backbone":
            if _normalize_atom_name(a.atom_name) in BACKBONE:
                out.append(a)
            continue
        raise ValueError(f"Unsupported atom_scope: {atom_scope!r} (expected single, backbone, or all)")
    return out


def _coords_from_records(records: list[AtomRecord]) -> np.ndarray:
    if not records:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray([a.coord for a in records], dtype=np.float64)


def _rmsd(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError(f"RMSD shape mismatch: {a.shape} vs {b.shape}")
    if a.shape[0] == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def _kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or a.shape[0] == 0:
        return float("nan")
    ca = np.mean(a, axis=0)
    cb = np.mean(b, axis=0)
    aa = a - ca
    bb = b - cb
    h = aa.T @ bb
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0.0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = cb - (r @ ca)
    aligned = (a @ r.T) + t
    return _rmsd(aligned, b)


def _pair_by_id(ref_records: list[AtomRecord], mob_records: list[AtomRecord]) -> tuple[np.ndarray, np.ndarray]:
    ref_map = {a.key: a.coord for a in ref_records}
    mob_map = {a.key: a.coord for a in mob_records}
    keys = sorted(set(ref_map.keys()) & set(mob_map.keys()))
    ref = np.asarray([ref_map[k] for k in keys], dtype=np.float64) if keys else np.zeros((0, 3), dtype=np.float64)
    mob = np.asarray([mob_map[k] for k in keys], dtype=np.float64) if keys else np.zeros((0, 3), dtype=np.float64)
    return ref, mob


def _pair_by_order(ref_records: list[AtomRecord], mob_records: list[AtomRecord]) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(ref_records), len(mob_records))
    ref = np.asarray([ref_records[i].coord for i in range(n)], dtype=np.float64) if n > 0 else np.zeros((0, 3), dtype=np.float64)
    mob = np.asarray([mob_records[i].coord for i in range(n)], dtype=np.float64) if n > 0 else np.zeros((0, 3), dtype=np.float64)
    return ref, mob


def _build_chain_groups(records: list[AtomRecord]) -> list[ChainAtomGroup]:
    chain_map: OrderedDict[str, list[AtomRecord]] = OrderedDict()
    for record in records:
        chain_id = record.key[0]
        chain_map.setdefault(chain_id, []).append(record)
    return [ChainAtomGroup(chain_id=chain_id, records=chain_records) for chain_id, chain_records in chain_map.items()]


def _pair_chain_groups_by_order(
    ref_groups: list[ChainAtomGroup],
    mob_groups: list[ChainAtomGroup],
) -> tuple[np.ndarray, np.ndarray]:
    ref_records: list[AtomRecord] = []
    mob_records: list[AtomRecord] = []
    for ref_group, mob_group in zip(ref_groups, mob_groups):
        n = min(len(ref_group.records), len(mob_group.records))
        ref_records.extend(ref_group.records[:n])
        mob_records.extend(mob_group.records[:n])
    return _coords_from_records(ref_records), _coords_from_records(mob_records)


def _pair_records_with_best_offset(
    ref_records: list[AtomRecord],
    mob_records: list[AtomRecord],
    max_offset: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    n_ref = len(ref_records)
    n_mob = len(mob_records)
    if n_ref == 0 or n_mob == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), 0
    if max_offset is None:
        max_offset = max(abs(n_ref - n_mob) + 1, CHAIN_OFFSET_PAD)
    candidates: list[tuple[float, float, int, int, int, np.ndarray, np.ndarray]] = []
    for offset in range(-max_offset, max_offset + 1):
        if offset >= 0:
            n_pair = min(n_ref - offset, n_mob)
            if n_pair <= 0:
                continue
            ref_slice = ref_records[offset : offset + n_pair]
            mob_slice = mob_records[:n_pair]
        else:
            n_pair = min(n_ref, n_mob + offset)
            if n_pair <= 0:
                continue
            ref_slice = ref_records[:n_pair]
            mob_slice = mob_records[-offset : -offset + n_pair]
        ref_coords = _coords_from_records(ref_slice)
        mob_coords = _coords_from_records(mob_slice)
        direct_rmsd = _rmsd(mob_coords, ref_coords)
        kabsch_rmsd = _kabsch_rmsd(mob_coords, ref_coords)
        candidates.append((kabsch_rmsd, direct_rmsd, -n_pair, abs(offset), offset, ref_coords, mob_coords))

    if not candidates:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), 0

    best_kabsch = min(item[0] for item in candidates)
    compatible_candidates = [item for item in candidates if item[0] <= best_kabsch + KABSCH_COMPAT_TOL]
    _, _, _, _, best_offset, best_ref, best_mob = min(
        compatible_candidates,
        key=lambda item: (item[1], item[0], item[2], item[3]),
    )
    return best_ref, best_mob, best_offset


def _pair_chain_groups_flexibly(
    ref_groups: list[ChainAtomGroup],
    mob_groups: list[ChainAtomGroup],
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    ref_parts: list[np.ndarray] = []
    mob_parts: list[np.ndarray] = []
    offsets: list[int] = []
    for ref_group, mob_group in zip(ref_groups, mob_groups):
        ref_part, mob_part, best_offset = _pair_records_with_best_offset(ref_group.records, mob_group.records)
        if ref_part.shape[0] == 0 or ref_part.shape != mob_part.shape:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), []
        ref_parts.append(ref_part)
        mob_parts.append(mob_part)
        offsets.append(best_offset)
    ref = np.concatenate(ref_parts, axis=0) if ref_parts else np.zeros((0, 3), dtype=np.float64)
    mob = np.concatenate(mob_parts, axis=0) if mob_parts else np.zeros((0, 3), dtype=np.float64)
    return ref, mob, offsets


def _pair_by_global_spatial_assignment(
    ref_groups: list[ChainAtomGroup],
    mob_groups: list[ChainAtomGroup],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    metadata: dict[str, object] = {
        "available": False,
        "group_signatures": ["global_spatial_assignment"],
        "group_shifts": {"global_spatial_assignment": None},
        "group_sizes": {"global_spatial_assignment": len(ref_groups)},
        "group_kabsch": {},
        "group_assignments": {},
        "group_offsets": {},
    }
    if not ref_groups or not mob_groups or len(ref_groups) != len(mob_groups):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), metadata

    ref_centers = np.asarray([np.mean(_coords_from_records(group.records), axis=0) for group in ref_groups], dtype=np.float64)
    mob_centers = np.asarray([np.mean(_coords_from_records(group.records), axis=0) for group in mob_groups], dtype=np.float64)
    ref_lengths = np.asarray([len(group.records) for group in ref_groups], dtype=np.float64)
    mob_lengths = np.asarray([len(group.records) for group in mob_groups], dtype=np.float64)
    cost = np.linalg.norm(ref_centers[:, None, :] - mob_centers[None, :, :], axis=2)
    cost = cost + CHAIN_LENGTH_SOFT_PENALTY * np.abs(ref_lengths[:, None] - mob_lengths[None, :])
    row_ind, col_ind = linear_sum_assignment(cost)
    ordered_pairs = sorted(zip(row_ind.tolist(), col_ind.tolist()), key=lambda item: item[0])
    aligned_ref_groups = [ref_groups[row_idx] for row_idx, _ in ordered_pairs]
    aligned_mob_groups = [mob_groups[col_idx] for _, col_idx in ordered_pairs]
    ref_part, mob_part, offsets = _pair_chain_groups_flexibly(aligned_ref_groups, aligned_mob_groups)
    if ref_part.shape[0] == 0 or ref_part.shape != mob_part.shape:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), metadata
    metadata["available"] = True
    metadata["group_assignments"]["global_spatial_assignment"] = [
        f"{aligned_ref_groups[i].chain_id}<-{aligned_mob_groups[i].chain_id}" for i in range(len(aligned_ref_groups))
    ]
    metadata["group_offsets"]["global_spatial_assignment"] = offsets
    metadata["group_kabsch"]["global_spatial_assignment"] = _kabsch_rmsd(mob_part, ref_part)
    return ref_part, mob_part, metadata


def _parse_chain_id_list(raw: str) -> list[str]:
    chain_ids = [part.strip() for part in str(raw).split(",") if part.strip()]
    if not chain_ids:
        raise ValueError("pseudo_symmetry_chains must list at least one chain id")
    if len(set(chain_ids)) != len(chain_ids):
        raise ValueError(f"duplicate chain ids in pseudo_symmetry_chains: {raw!r}")
    return chain_ids


def _pair_other_chains_by_id(
    ref_group_map: dict[str, ChainAtomGroup],
    mob_group_map: dict[str, ChainAtomGroup],
    *,
    excluded_chain_ids: set[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    ref_parts: list[np.ndarray] = []
    mob_parts: list[np.ndarray] = []
    assignments: list[str] = []
    offsets: list[int] = []
    for chain_id in sorted(set(ref_group_map) - excluded_chain_ids):
        if chain_id not in mob_group_map:
            raise ValueError(f"mobile structure missing chain {chain_id!r} required for id pairing")
        ref_part, mob_part, offset = _pair_records_with_best_offset(
            ref_group_map[chain_id].records,
            mob_group_map[chain_id].records,
        )
        if ref_part.shape[0] == 0 or ref_part.shape != mob_part.shape:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), {"available": False}
        ref_parts.append(ref_part)
        mob_parts.append(mob_part)
        assignments.append(f"{chain_id}<-{chain_id}")
        offsets.append(offset)
    if not ref_parts:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), {
            "available": True,
            "group_assignments": {"other_chains": []},
            "group_offsets": {"other_chains": []},
        }
    return (
        np.concatenate(ref_parts, axis=0),
        np.concatenate(mob_parts, axis=0),
        {
            "available": True,
            "group_assignments": {"other_chains": assignments},
            "group_offsets": {"other_chains": offsets},
        },
    )


def _pair_by_pseudo_symmetry_chains(
    ref_records: list[AtomRecord],
    mob_records: list[AtomRecord],
    symmetric_chain_ids: list[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Pair atoms while treating selected chains as interchangeable (length-tolerant)."""
    ref_groups = _build_chain_groups(ref_records)
    mob_groups = _build_chain_groups(mob_records)
    ref_group_map = {group.chain_id: group for group in ref_groups}
    mob_group_map = {group.chain_id: group for group in mob_groups}
    symmetric_set = set(symmetric_chain_ids)

    metadata: dict[str, object] = {
        "available": False,
        "pseudo_symmetry_chains": list(symmetric_chain_ids),
        "group_assignments": {},
        "group_offsets": {},
        "group_kabsch": {},
        "permutation_count": 0,
    }

    missing_ref = [chain_id for chain_id in symmetric_chain_ids if chain_id not in ref_group_map]
    missing_mob = [chain_id for chain_id in symmetric_chain_ids if chain_id not in mob_group_map]
    if missing_ref or missing_mob:
        raise ValueError(
            "pseudo_symmetry_chains not found in both structures: "
            f"missing_ref={missing_ref} missing_mob={missing_mob}"
        )

    other_ref, other_mob, other_meta = _pair_other_chains_by_id(
        ref_group_map,
        mob_group_map,
        excluded_chain_ids=symmetric_set,
    )
    if not other_meta.get("available", False):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), metadata

    ref_sym_groups = [ref_group_map[chain_id] for chain_id in symmetric_chain_ids]
    mob_sym_groups = [mob_group_map[chain_id] for chain_id in symmetric_chain_ids]
    n_sym = len(symmetric_chain_ids)
    if math.factorial(n_sym) > SYMMETRY_MAX_GROUP_PERMUTATIONS:
        raise ValueError(
            f"pseudo_symmetry_chains has {n_sym} chains ({math.factorial(n_sym)} permutations); "
            f"limit is {SYMMETRY_MAX_GROUP_PERMUTATIONS}"
        )

    scored: list[tuple[float, float, int, int, tuple[int, ...], list[int], np.ndarray, np.ndarray]] = []
    for perm in itertools.permutations(range(n_sym)):
        ref_parts: list[np.ndarray] = []
        mob_parts: list[np.ndarray] = []
        offsets: list[int] = []
        valid = True
        for ref_idx, mob_idx in enumerate(perm):
            ref_part, mob_part, offset = _pair_records_with_best_offset(
                ref_sym_groups[ref_idx].records,
                mob_sym_groups[mob_idx].records,
            )
            if ref_part.shape[0] == 0 or ref_part.shape != mob_part.shape:
                valid = False
                break
            ref_parts.append(ref_part)
            mob_parts.append(mob_part)
            offsets.append(offset)
        if not valid:
            continue
        sym_ref = np.concatenate(ref_parts, axis=0)
        sym_mob = np.concatenate(mob_parts, axis=0)
        if other_ref.shape[0] > 0:
            sym_ref = np.concatenate([other_ref, sym_ref], axis=0)
            sym_mob = np.concatenate([other_mob, sym_mob], axis=0)
        direct_rmsd = _rmsd(sym_mob, sym_ref)
        kabsch_rmsd = _kabsch_rmsd(sym_mob, sym_ref)
        offset_penalty = sum(abs(offset) for offset in offsets)
        identity_pref = 0 if perm == tuple(range(n_sym)) else 1
        scored.append((direct_rmsd, kabsch_rmsd, offset_penalty, identity_pref, perm, offsets, sym_ref, sym_mob))

    metadata["permutation_count"] = math.factorial(n_sym)
    if not scored:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), metadata

    _, _, _, _, best_perm, best_offsets, best_ref, best_mob = min(
        scored,
        key=lambda item: (item[0], item[1], item[2], item[3]),
    )
    assignments = [
        f"{symmetric_chain_ids[ref_idx]}<-{symmetric_chain_ids[mob_idx]}"
        for ref_idx, mob_idx in enumerate(best_perm)
    ]
    sym_ref_only = best_ref[other_ref.shape[0] :] if other_ref.shape[0] > 0 else best_ref
    sym_mob_only = best_mob[other_mob.shape[0] :] if other_mob.shape[0] > 0 else best_mob
    metadata["available"] = True
    metadata["group_assignments"] = {
        "pseudo_symmetry": assignments,
        **dict(other_meta.get("group_assignments") or {}),
    }
    metadata["group_offsets"] = {
        "pseudo_symmetry": best_offsets,
        **dict(other_meta.get("group_offsets") or {}),
    }
    metadata["group_kabsch"] = {
        "pseudo_symmetry": _kabsch_rmsd(sym_mob_only, sym_ref_only),
    }
    return best_ref, best_mob, metadata


def _pair_by_symmetry_cyclic(
    ref_records: list[AtomRecord],
    mob_records: list[AtomRecord],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    ref_groups = _build_chain_groups(ref_records)
    mob_groups = _build_chain_groups(mob_records)
    metadata: dict[str, object] = {
        "available": False,
        "group_signatures": [],
        "group_shifts": {},
        "group_sizes": {},
        "group_kabsch": {},
        "group_assignments": {},
        "group_offsets": {},
    }

    if not ref_groups or not mob_groups or len(ref_groups) != len(mob_groups):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), metadata

    ref_sig_map: OrderedDict[tuple[object, ...], list[ChainAtomGroup]] = OrderedDict()
    mob_sig_map: OrderedDict[tuple[object, ...], list[ChainAtomGroup]] = OrderedDict()
    for group in ref_groups:
        ref_sig_map.setdefault(group.signature, []).append(group)
    for group in mob_groups:
        mob_sig_map.setdefault(group.signature, []).append(group)

    if set(ref_sig_map.keys()) != set(mob_sig_map.keys()):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), metadata

    def _format_signature(signature: tuple[object, ...]) -> str:
        n_atoms = int(signature[0])
        n_residues = int(signature[1])
        atom_hist = signature[2]
        atom_hist_text = ",".join(f"{name}:{count}" for name, count in atom_hist)
        return f"atoms={n_atoms}|residues={n_residues}|atomscope={atom_hist_text}"

    def _iter_group_assignments(group_size: int) -> list[tuple[tuple[int, ...], int | None]]:
        if group_size <= 0:
            return []
        seen: set[tuple[int, ...]] = set()
        candidates: list[tuple[tuple[int, ...], int | None]] = []
        identity = tuple(range(group_size))
        seen.add(identity)
        candidates.append((identity, 0))
        for shift in range(1, group_size):
            perm = tuple((i + shift) % group_size for i in range(group_size))
            if perm in seen:
                continue
            seen.add(perm)
            candidates.append((perm, shift))
        if math.factorial(group_size) <= SYMMETRY_MAX_GROUP_PERMUTATIONS:
            for perm in itertools.permutations(range(group_size)):
                if perm in seen:
                    continue
                seen.add(perm)
                candidates.append((perm, None))
        return candidates

    def _collect_group_candidates(
        ref_group_list: list[ChainAtomGroup],
        mob_group_list: list[ChainAtomGroup],
        *,
        cyclic_only: bool,
    ) -> list[tuple[tuple[int, ...], int | None, list[int], np.ndarray, np.ndarray]]:
        group_size = len(ref_group_list)
        candidates: list[tuple[tuple[int, ...], int | None, list[int], np.ndarray, np.ndarray]] = []
        for perm, cyclic_shift in _iter_group_assignments(group_size):
            if cyclic_only and cyclic_shift is None:
                continue
            aligned_ref_groups = ref_group_list
            aligned_mob_groups = [mob_group_list[col_idx] for col_idx in perm]
            ref_part, mob_part, offsets = _pair_chain_groups_flexibly(aligned_ref_groups, aligned_mob_groups)
            if ref_part.shape[0] == 0 or ref_part.shape != mob_part.shape:
                continue
            candidates.append((perm, cyclic_shift, offsets, ref_part, mob_part))
        return candidates

    def _select_group_candidate(
        candidates: list[tuple[tuple[int, ...], int | None, list[int], np.ndarray, np.ndarray]],
    ) -> tuple[tuple[int, ...], int | None, list[int], np.ndarray, np.ndarray] | None:
        if not candidates:
            return None
        scored: list[tuple[float, float, int, int, int, tuple[int, ...], int | None, list[int], np.ndarray, np.ndarray]] = []
        for perm, cyclic_shift, offsets, ref_part, mob_part in candidates:
            chosen_kabsch = _kabsch_rmsd(mob_part, ref_part)
            chosen_direct = _rmsd(mob_part, ref_part)
            scored.append(
                (
                    chosen_kabsch,
                    chosen_direct,
                    sum(abs(offset) for offset in offsets),
                    0 if cyclic_shift is not None else 1,
                    0 if perm == tuple(range(len(perm))) else 1,
                    perm,
                    cyclic_shift,
                    offsets,
                    ref_part,
                    mob_part,
                )
            )
        best_kabsch = min(item[0] for item in scored)
        compatible = [item for item in scored if item[0] <= best_kabsch + KABSCH_COMPAT_TOL]
        _, _, _, _, _, perm, cyclic_shift, offsets, ref_part, mob_part = min(
            compatible,
            key=lambda item: (item[1], item[0], item[2], item[3], item[4]),
        )
        return perm, cyclic_shift, offsets, ref_part, mob_part

    singleton_entries: list[
        tuple[str, np.ndarray, np.ndarray, list[int], list[ChainAtomGroup], list[ChainAtomGroup]]
    ] = []
    repeated_entries: list[
        tuple[str, list[ChainAtomGroup], list[ChainAtomGroup], list[tuple[tuple[int, ...], int | None, list[int], np.ndarray, np.ndarray]]]
    ] = []
    repeated_group_found = False

    for signature, ref_group_list in ref_sig_map.items():
        mob_group_list = mob_sig_map[signature]
        if len(ref_group_list) != len(mob_group_list):
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), metadata
        group_size = len(ref_group_list)
        signature_key = _format_signature(signature)
        metadata["group_signatures"].append(signature_key)
        metadata["group_sizes"][signature_key] = group_size
        if group_size > 1:
            repeated_group_found = True
            group_candidates = _collect_group_candidates(ref_group_list, mob_group_list, cyclic_only=True)
            if not group_candidates:
                return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), metadata
            repeated_entries.append((signature_key, ref_group_list, mob_group_list, group_candidates))
            continue

        ref_part, mob_part, offsets = _pair_chain_groups_flexibly(ref_group_list, mob_group_list)
        if ref_part.shape[0] == 0 or ref_part.shape != mob_part.shape:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), metadata
        metadata["group_assignments"][signature_key] = [
            f"{ref_group_list[i].chain_id}<-{mob_group_list[i].chain_id}" for i in range(group_size)
        ]
        metadata["group_offsets"][signature_key] = offsets
        metadata["group_shifts"][signature_key] = 0
        metadata["group_kabsch"][signature_key] = _kabsch_rmsd(mob_part, ref_part)
        singleton_entries.append((signature_key, ref_part, mob_part, offsets, ref_group_list, mob_group_list))

    if not repeated_group_found:
        if len(ref_groups) > 1:
            return _pair_by_global_spatial_assignment(ref_groups, mob_groups)
        metadata["available"] = bool(singleton_entries)
        ref = np.concatenate([entry[1] for entry in singleton_entries], axis=0) if singleton_entries else np.zeros((0, 3), dtype=np.float64)
        mob = np.concatenate([entry[2] for entry in singleton_entries], axis=0) if singleton_entries else np.zeros((0, 3), dtype=np.float64)
        return ref, mob, metadata

    def _joint_search(
        cyclic_only: bool,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[tuple[int, ...], int | None, list[int], np.ndarray, np.ndarray]]] | None:
        cand_lists: list[list[tuple[tuple[int, ...], int | None, list[int], np.ndarray, np.ndarray]]] = []
        for signature_key, ref_group_list, mob_group_list, _ in repeated_entries:
            group_candidates = _collect_group_candidates(ref_group_list, mob_group_list, cyclic_only=cyclic_only)
            if not group_candidates:
                return None
            cand_lists.append(group_candidates)
        product_size = 1
        for group_candidates in cand_lists:
            product_size *= len(group_candidates)
        if product_size > SYMMETRY_MAX_JOINT_COMBINATIONS:
            return None

        singleton_ref = (
            np.concatenate([entry[1] for entry in singleton_entries], axis=0)
            if singleton_entries
            else np.zeros((0, 3), dtype=np.float64)
        )
        singleton_mob = (
            np.concatenate([entry[2] for entry in singleton_entries], axis=0)
            if singleton_entries
            else np.zeros((0, 3), dtype=np.float64)
        )

        scored: list[
            tuple[float, float, int, int, int, tuple[tuple[int, ...], int | None, list[int], np.ndarray, np.ndarray], ...]
        ] = []
        for combo in itertools.product(*cand_lists):
            ref_parts = [singleton_ref] + [candidate[3] for candidate in combo]
            mob_parts = [singleton_mob] + [candidate[4] for candidate in combo]
            ref = np.concatenate(ref_parts, axis=0)
            mob = np.concatenate(mob_parts, axis=0)
            chosen_kabsch = _kabsch_rmsd(mob, ref)
            chosen_direct = _rmsd(mob, ref)
            offset_penalty = sum(abs(offset) for candidate in combo for offset in candidate[2])
            shift_pref = sum(0 if candidate[1] is not None and candidate[1] == 0 else (1 if candidate[1] is not None else 2) for candidate in combo)
            identity_pref = sum(0 if candidate[0] == tuple(range(len(candidate[0]))) else 1 for candidate in combo)
            scored.append((chosen_kabsch, chosen_direct, offset_penalty, shift_pref, identity_pref, combo))

        if not scored:
            return None
        best_kabsch = min(item[0] for item in scored)
        compatible = [item for item in scored if item[0] <= best_kabsch + KABSCH_COMPAT_TOL]
        _, _, _, _, _, best_combo = min(compatible, key=lambda item: (item[1], item[0], item[2], item[3], item[4]))
        ref_parts = [singleton_ref] + [candidate[3] for candidate in best_combo]
        mob_parts = [singleton_mob] + [candidate[4] for candidate in best_combo]
        return np.concatenate(ref_parts, axis=0), np.concatenate(mob_parts, axis=0), list(best_combo)

    joint_result = _joint_search(cyclic_only=True)
    if joint_result is not None:
        ref_probe, mob_probe, _ = joint_result
        probe_direct = _rmsd(mob_probe, ref_probe)
        probe_kabsch = _kabsch_rmsd(mob_probe, ref_probe)
        if (
            probe_direct > POSE_EQUIV_DIRECT_CUTOFF
            and probe_kabsch < POSE_EQUIV_KABSCH_CUTOFF
            and (probe_direct - probe_kabsch) > POSE_EQUIV_GAP_CUTOFF
        ):
            expanded_result = _joint_search(cyclic_only=False)
            if expanded_result is not None:
                ref_exp, mob_exp, _ = expanded_result
                exp_direct = _rmsd(mob_exp, ref_exp)
                exp_kabsch = _kabsch_rmsd(mob_exp, ref_exp)
                best_kabsch = min(probe_kabsch, exp_kabsch)
                probe_ok = probe_kabsch <= best_kabsch + KABSCH_COMPAT_TOL
                exp_ok = exp_kabsch <= best_kabsch + KABSCH_COMPAT_TOL
                if exp_ok and (not probe_ok or exp_direct < probe_direct):
                    joint_result = expanded_result
    if joint_result is None:
        joint_result = _joint_search(cyclic_only=False)
    if joint_result is None:
        all_ref_parts = [entry[1] for entry in singleton_entries]
        all_mob_parts = [entry[2] for entry in singleton_entries]
        for signature_key, ref_group_list, mob_group_list, group_candidates in repeated_entries:
            chosen = _select_group_candidate(group_candidates)
            if chosen is None:
                return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), metadata
            perm, cyclic_shift, offsets, ref_part, mob_part = chosen
            aligned_mob_groups = [mob_group_list[col_idx] for col_idx in perm]
            metadata["group_assignments"][signature_key] = [
                f"{ref_group_list[i].chain_id}<-{aligned_mob_groups[i].chain_id}" for i in range(len(ref_group_list))
            ]
            metadata["group_offsets"][signature_key] = offsets
            metadata["group_shifts"][signature_key] = cyclic_shift if cyclic_shift is not None else 0
            metadata["group_kabsch"][signature_key] = _kabsch_rmsd(mob_part, ref_part)
            all_ref_parts.append(ref_part)
            all_mob_parts.append(mob_part)
        metadata["available"] = True
        ref = np.concatenate(all_ref_parts, axis=0) if all_ref_parts else np.zeros((0, 3), dtype=np.float64)
        mob = np.concatenate(all_mob_parts, axis=0) if all_mob_parts else np.zeros((0, 3), dtype=np.float64)
        return ref, mob, metadata

    ref, mob, best_combo = joint_result
    for (signature_key, ref_group_list, mob_group_list, _), candidate in zip(repeated_entries, best_combo):
        perm, cyclic_shift, offsets, ref_part, mob_part = candidate
        aligned_mob_groups = [mob_group_list[col_idx] for col_idx in perm]
        metadata["group_assignments"][signature_key] = [
            f"{ref_group_list[i].chain_id}<-{aligned_mob_groups[i].chain_id}" for i in range(len(ref_group_list))
        ]
        metadata["group_offsets"][signature_key] = offsets
        metadata["group_shifts"][signature_key] = cyclic_shift if cyclic_shift is not None else 0
        metadata["group_kabsch"][signature_key] = _kabsch_rmsd(mob_part, ref_part)
    metadata["available"] = True
    return ref, mob, metadata


def _auto_fallback_branch_equivalent(
    ref_records: list[AtomRecord],
    mob_records: list[AtomRecord],
    *,
    selected_mode: str,
    ref: np.ndarray,
    mob: np.ndarray,
    direct_rmsd: float,
    kabsch_rmsd: float,
    symmetry_metadata: dict[str, object],
    min_pairs: int,
) -> tuple[str, np.ndarray, np.ndarray, float, float, dict[str, object]]:
    """When auto picks id with global-pose branch mismatch, prefer symmetry-aware pairing."""
    if selected_mode != "id":
        return selected_mode, ref, mob, direct_rmsd, kabsch_rmsd, symmetry_metadata

    _, branch_equivalent = _classify_pose_relation(
        direct_rmsd=direct_rmsd,
        kabsch_rmsd=kabsch_rmsd,
        pair_count=int(ref.shape[0]),
        min_pairs=min_pairs,
    )
    if not branch_equivalent:
        return selected_mode, ref, mob, direct_rmsd, kabsch_rmsd, symmetry_metadata

    ref_sym, mob_sym, sym_meta = _pair_by_symmetry_cyclic(ref_records, mob_records)
    if ref_sym.shape[0] >= min_pairs:
        sym_direct = _rmsd(mob_sym, ref_sym)
        sym_kabsch = _kabsch_rmsd(mob_sym, ref_sym)
        sym_relation, _ = _classify_pose_relation(
            direct_rmsd=sym_direct,
            kabsch_rmsd=sym_kabsch,
            pair_count=int(ref_sym.shape[0]),
            min_pairs=min_pairs,
        )
        if sym_relation == "direct_pose_consistent":
            return "symmetry_cyclic", ref_sym, mob_sym, sym_direct, sym_kabsch, sym_meta

    return selected_mode, ref, mob, direct_rmsd, kabsch_rmsd, symmetry_metadata


def _classify_pose_relation(
    direct_rmsd: float,
    kabsch_rmsd: float,
    *,
    pair_count: int,
    min_pairs: int,
) -> tuple[str, bool]:
    if pair_count < int(min_pairs) or not np.isfinite(direct_rmsd) or not np.isfinite(kabsch_rmsd):
        return "insufficient_pairs", False
    gap = float(direct_rmsd - kabsch_rmsd)
    if (
        direct_rmsd > POSE_EQUIV_DIRECT_CUTOFF
        and kabsch_rmsd < POSE_EQUIV_KABSCH_CUTOFF
        and gap > POSE_EQUIV_GAP_CUTOFF
    ):
        return "branch_or_global_pose_mismatch", True
    if direct_rmsd <= 5.0:
        return "direct_pose_consistent", False
    return "geometric_mismatch", False


def _nn_rmsd(ref_records: list[AtomRecord], mob_records: list[AtomRecord]) -> float:
    ref = _coords_from_records(ref_records)
    mob = _coords_from_records(mob_records)
    if ref.shape[0] == 0 or mob.shape[0] == 0:
        return float("nan")
    tree = cKDTree(ref)
    d, _ = tree.query(mob, k=1)
    return float(np.sqrt(np.mean(d**2)))


def get_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--ref", "-r", required=True, type=str, help="Reference structure (.pdb/.cif/.mmcif)")
    parser.add_argument("--mobile", "-m", required=True, type=str, help="Mobile/aligned structure (.pdb/.cif/.mmcif)")
    parser.add_argument(
        "--atom_scope",
        type=str.lower,
        default="single",
        choices=["single", "backbone", "all"],
        help=(
            "Atom subset for RMSD. single=per-residue CA (protein) + C3' (nucleic), "
            "MM-align++/US-align convention; backbone=all backbone atoms; all=heavy atoms. "
            "default: single"
        ),
    )
    parser.add_argument(
        "--pair_mode",
        type=str.lower,
        default="auto",
        choices=["auto", "id", "order", "nn", "symmetry_cyclic"],
        help="How to pair atoms; default: auto",
    )
    parser.add_argument(
        "--min_pairs",
        type=int,
        default=10,
        help="Minimum paired atoms required for id/order in auto mode; default: 10",
    )
    parser.add_argument(
        "--include_hydrogen",
        action="store_true",
        default=False,
        help="Include hydrogens in RMSD calculation; default: False",
    )
    parser.add_argument(
        "--pseudo_symmetry_chains",
        type=str,
        default=None,
        help=(
            "Optional comma-separated chain ids treated as interchangeable when pairing atoms "
            "(e.g. A,B,C,D). Off by default. direct_rmsd uses original input coordinates; only "
            "atom pairing and within-chain residue offsets are optimized."
        ),
    )
    return parser


def main(args):
    ref_path = str(Path(args.ref).expanduser().resolve())
    mob_path = str(Path(args.mobile).expanduser().resolve())

    ref_all = _parse_structure_atoms(ref_path)
    mob_all = _parse_structure_atoms(mob_path)
    ref_records = _filter_atoms(ref_all, atom_scope=args.atom_scope, include_hydrogen=bool(args.include_hydrogen))
    mob_records = _filter_atoms(mob_all, atom_scope=args.atom_scope, include_hydrogen=bool(args.include_hydrogen))

    pair_mode = str(args.pair_mode).lower()
    selected_mode = pair_mode
    pseudo_chain_ids: list[str] | None = None
    if args.pseudo_symmetry_chains:
        pseudo_chain_ids = _parse_chain_id_list(args.pseudo_symmetry_chains)

    ref = np.zeros((0, 3), dtype=np.float64)
    mob = np.zeros((0, 3), dtype=np.float64)
    nn_rmsd = float("nan")
    symmetry_metadata: dict[str, object] = {
        "available": False,
        "group_signatures": [],
        "group_shifts": {},
        "group_sizes": {},
        "group_kabsch": {},
        "group_assignments": {},
        "group_offsets": {},
    }

    if pseudo_chain_ids is not None:
        ref, mob, symmetry_metadata = _pair_by_pseudo_symmetry_chains(ref_records, mob_records, pseudo_chain_ids)
        selected_mode = "pseudo_symmetry"
    elif pair_mode == "id":
        ref, mob = _pair_by_id(ref_records, mob_records)
    elif pair_mode == "order":
        ref, mob = _pair_by_order(ref_records, mob_records)
    elif pair_mode == "symmetry_cyclic":
        ref, mob, symmetry_metadata = _pair_by_symmetry_cyclic(ref_records, mob_records)
        selected_mode = "symmetry_cyclic"
    elif pair_mode == "nn":
        nn_rmsd = _nn_rmsd(ref_records, mob_records)
    elif pair_mode == "auto":
        ref_id, mob_id = _pair_by_id(ref_records, mob_records)
        candidates: list[tuple[str, np.ndarray, np.ndarray, dict[str, object]]] = []
        if ref_id.shape[0] >= int(args.min_pairs):
            candidates.append(("id", ref_id, mob_id, symmetry_metadata))
        ref_sym, mob_sym, symmetry_candidate_metadata = _pair_by_symmetry_cyclic(ref_records, mob_records)
        if ref_sym.shape[0] >= int(args.min_pairs):
            candidates.append(("symmetry_cyclic", ref_sym, mob_sym, symmetry_candidate_metadata))
        ref_ord, mob_ord = _pair_by_order(ref_records, mob_records)
        if ref_ord.shape[0] >= int(args.min_pairs):
            candidates.append(("order", ref_ord, mob_ord, symmetry_metadata))
        if candidates:
            scored_candidates: list[tuple[float, float, int, int, str, np.ndarray, np.ndarray, dict[str, object]]] = []
            mode_rank = {"symmetry_cyclic": 0, "id": 1, "order": 2}
            for mode_name, cand_ref, cand_mob, cand_meta in candidates:
                cand_direct = _rmsd(cand_mob, cand_ref)
                cand_kabsch = _kabsch_rmsd(cand_mob, cand_ref)
                scored_candidates.append(
                    (
                        cand_kabsch,
                        cand_direct,
                        -cand_ref.shape[0],
                        mode_rank.get(mode_name, 99),
                        mode_name,
                        cand_ref,
                        cand_mob,
                        cand_meta,
                    )
                )
            best_kabsch = min(item[0] for item in scored_candidates)
            compatible_candidates = [item for item in scored_candidates if item[0] <= best_kabsch + KABSCH_COMPAT_TOL]
            best_direct = min(item[1] for item in compatible_candidates)
            symmetry_equiv_candidates = [
                item
                for item in compatible_candidates
                if item[4] == "symmetry_cyclic"
                and bool(item[7].get("available", False))
                and abs(float(item[1]) - float(best_direct)) <= 1e-6
            ]
            if symmetry_equiv_candidates:
                _, _, _, _, best_mode, best_ref, best_mob, best_meta = min(
                    symmetry_equiv_candidates,
                    key=lambda x: (x[0], x[1], x[2], x[3]),
                )
            else:
                _, _, _, _, best_mode, best_ref, best_mob, best_meta = min(
                    compatible_candidates,
                    key=lambda x: (x[1], x[0], x[2], x[3]),
                )
            ref, mob = best_ref, best_mob
            selected_mode = best_mode
            symmetry_metadata = best_meta
        else:
            selected_mode = "nn"
            nn_rmsd = _nn_rmsd(ref_records, mob_records)
    else:
        raise ValueError(f"Unsupported pair_mode: {pair_mode}")

    if selected_mode == "nn":
        direct_rmsd = float("nan")
        kabsch_rmsd = float("nan")
        pair_count = 0
    else:
        pair_count = int(ref.shape[0])
        if pair_count == 0:
            direct_rmsd = float("nan")
            kabsch_rmsd = float("nan")
        else:
            direct_rmsd = _rmsd(mob, ref)
            kabsch_rmsd = _kabsch_rmsd(mob, ref)
    if pair_mode == "auto" and pseudo_chain_ids is None and selected_mode != "nn":
        selected_mode, ref, mob, direct_rmsd, kabsch_rmsd, symmetry_metadata = _auto_fallback_branch_equivalent(
            ref_records,
            mob_records,
            selected_mode=selected_mode,
            ref=ref,
            mob=mob,
            direct_rmsd=direct_rmsd,
            kabsch_rmsd=kabsch_rmsd,
            symmetry_metadata=symmetry_metadata,
            min_pairs=int(args.min_pairs),
        )
        pair_count = int(ref.shape[0])
    pose_relation, branch_equivalent = _classify_pose_relation(
        direct_rmsd=direct_rmsd,
        kabsch_rmsd=kabsch_rmsd,
        pair_count=pair_count,
        min_pairs=int(args.min_pairs),
    )
    pose_gap = (
        float(direct_rmsd - kabsch_rmsd)
        if np.isfinite(direct_rmsd) and np.isfinite(kabsch_rmsd)
        else float("nan")
    )

    print(f"# [RMSD] ref={ref_path}")
    print(f"# [RMSD] mobile={mob_path}")
    print(f"# [RMSD] atom_scope={args.atom_scope}")
    print(f"# [RMSD] pair_mode={pair_mode} selected={selected_mode}")
    if pseudo_chain_ids is not None:
        print(f"# [RMSD] pseudo_symmetry_chains={','.join(pseudo_chain_ids)}")
        print(f"# [RMSD] pseudo_symmetry_permutations={symmetry_metadata.get('permutation_count', 0)}")
    print(f"# [RMSD] ref_atoms={len(ref_records)} mobile_atoms={len(mob_records)} paired={pair_count}")
    print(f"# [RMSD] direct_rmsd={direct_rmsd}")
    print(f"# [RMSD] kabsch_rmsd={kabsch_rmsd}")
    print(f"# [RMSD] superposed_rmsd={kabsch_rmsd}")
    print(f"# [RMSD] direct_minus_kabsch={pose_gap}")
    print(f"# [RMSD] nn_rmsd={nn_rmsd}")
    print(f"# [RMSD] pose_relation={pose_relation}")
    print(f"# [RMSD] branch_equivalent={branch_equivalent}")
    print(f"# [RMSD] symmetry_available={symmetry_metadata.get('available', False)}")
    if symmetry_metadata.get("group_shifts"):
        print(f"# [RMSD] symmetry_group_shifts={symmetry_metadata['group_shifts']}")
    if symmetry_metadata.get("group_sizes"):
        print(f"# [RMSD] symmetry_group_sizes={symmetry_metadata['group_sizes']}")
    if symmetry_metadata.get("group_kabsch"):
        print(f"# [RMSD] symmetry_group_kabsch={symmetry_metadata['group_kabsch']}")
    if symmetry_metadata.get("group_assignments"):
        print(f"# [RMSD] symmetry_group_assignments={symmetry_metadata['group_assignments']}")
    if symmetry_metadata.get("group_offsets"):
        print(f"# [RMSD] symmetry_group_offsets={symmetry_metadata['group_offsets']}")

    try:
        if (
            selected_mode != "nn"
            and np.isfinite(direct_rmsd)
            and np.isfinite(kabsch_rmsd)
            and pair_count >= int(args.min_pairs)
            and branch_equivalent
        ):
            print(
                "# [RMSD] note=direct_rmsd is large but superposed/kabsch_rmsd is small. "
                "The two structures are nearly identical after an extra rigid-body superposition. "
                "This is common for symmetric assemblies or when the two aligned results land in "
                "different but equivalent global poses."
            )
    except Exception:
        pass

    return {
        "ref": ref_path,
        "mobile": mob_path,
        "atom_scope": args.atom_scope,
        "pair_mode": pair_mode,
        "selected_mode": selected_mode,
        "ref_atoms": len(ref_records),
        "mobile_atoms": len(mob_records),
        "paired_atoms": pair_count,
        "direct_rmsd": direct_rmsd,
        "kabsch_rmsd": kabsch_rmsd,
        "superposed_rmsd": kabsch_rmsd,
        "direct_minus_kabsch": pose_gap,
        "nn_rmsd": nn_rmsd,
        "pose_relation": pose_relation,
        "branch_equivalent": branch_equivalent,
        "symmetry_available": symmetry_metadata.get("available", False),
        "symmetry_group_shifts": symmetry_metadata.get("group_shifts", {}),
        "symmetry_group_sizes": symmetry_metadata.get("group_sizes", {}),
        "symmetry_group_kabsch": symmetry_metadata.get("group_kabsch", {}),
        "symmetry_group_assignments": symmetry_metadata.get("group_assignments", {}),
        "symmetry_group_offsets": symmetry_metadata.get("group_offsets", {}),
        "pseudo_symmetry_chains": pseudo_chain_ids,
        "pseudo_symmetry_permutations": symmetry_metadata.get("permutation_count"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate RMSD between two structures.")
    args = get_args(parser).parse_args()
    main(args)
