"""Extract LDPS points from a structure file (structure-as-primary-input path only).

Used when ``emmatch run`` is invoked with ``--input*_structure`` as the sole LDPS
source (no ``--input*_mc_map``). Protein/nucleic representative atoms follow
MM-align++ convention by default (CA / C3').
"""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np

from emmatch.pipeline.ldps_io import LdpsData, detect_file_type

# MM-align++ / US-align per-residue representatives (see emmatch.scripts.calculate_rmsd).
DEFAULT_PROTEIN_ATOMS: tuple[str, ...] = ("CA",)
DEFAULT_NUCLEIC_ATOMS: tuple[str, ...] = ("C3'", "C3*", "C4'", "P")


def parse_atom_name_list(spec: str | None, *, fallback: tuple[str, ...]) -> tuple[str, ...]:
    """Parse comma/space-separated atom names; empty tokens dropped."""
    if spec is None:
        return fallback
    text = str(spec).strip()
    if not text:
        return fallback
    parts = [p.strip().replace('"', "") for p in text.replace(";", ",").split(",")]
    names = tuple(p for p in parts if p)
    return names if names else fallback


def structure_atom_selection_from_args(args: argparse.Namespace) -> tuple[tuple[str, ...], tuple[str, ...]]:
    protein = parse_atom_name_list(getattr(args, "structure_protein_atoms", None), fallback=DEFAULT_PROTEIN_ATOMS)
    nucleic = parse_atom_name_list(getattr(args, "structure_nucleic_atoms", None), fallback=DEFAULT_NUCLEIC_ATOMS)
    return protein, nucleic


def _normalize_atom_name(name: str) -> str:
    return str(name).strip().replace('"', "")


def _unique_names_in_order(names: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for name in names:
        key = _normalize_atom_name(name)
        if key not in seen:
            out.append(key)
            seen.add(key)
    return tuple(out)


def extract_backbone_ldps(
    structure_path: str,
    *,
    protein_atoms: Sequence[str] = DEFAULT_PROTEIN_ATOMS,
    nucleic_atoms: Sequence[str] = DEFAULT_NUCLEIC_ATOMS,
) -> LdpsData:
    try:
        from Bio.PDB import MMCIFParser, PDBParser
    except Exception as exc:
        raise ImportError("biopython is required for structure backbone extraction") from exc

    protein_names = _unique_names_in_order(protein_atoms)
    nucleic_names = _unique_names_in_order(nucleic_atoms)
    if not protein_names and not nucleic_names:
        raise ValueError("At least one protein or nucleic representative atom name is required")

    ftype = detect_file_type(structure_path)
    if ftype not in {"pdb", "cif"}:
        raise ValueError(f"Structure format must be pdb/cif, got: {structure_path}")

    parser = PDBParser(QUIET=True) if ftype == "pdb" else MMCIFParser(QUIET=True)
    structure = parser.get_structure("input", structure_path)
    model = structure[0]

    coords = []
    dens = []
    labels = []

    for residue in model.get_residues():
        hetflag, _resseq, _icode = residue.get_id()
        if str(hetflag).strip() not in {"", " "}:
            continue
        atom_map = {}
        for atom in residue.get_atoms():
            if str(getattr(atom, "element", "")).strip().upper() == "H":
                continue
            aname = _normalize_atom_name(atom.get_name())
            atom_map[aname] = atom

        added = False
        for atom_name in protein_names:
            atom = atom_map.get(atom_name)
            if atom is None:
                continue
            coords.append(atom.get_coord())
            dens.append(1.0)
            labels.append(1)
            added = True
            break

        if added:
            continue

        for atom_name in nucleic_names:
            atom = atom_map.get(atom_name)
            if atom is None:
                continue
            coords.append(atom.get_coord())
            dens.append(1.0)
            labels.append(2)
            added = True
            break

    if len(coords) == 0:
        raise ValueError(
            "No representative backbone atoms extracted from structure. "
            f"protein_atoms={protein_names}; nucleic_atoms={nucleic_names}"
        )

    n_prot = int(np.sum(np.asarray(labels) == 1))
    n_nuc = int(np.sum(np.asarray(labels) == 2))
    print(
        f"# [StructureLDPS] {structure_path}: n_ldps={len(coords)} "
        f"(protein={n_prot}, nucleic={n_nuc}); "
        f"protein_atoms={protein_names}; nucleic_atoms={nucleic_names}"
    )

    return LdpsData(
        coords=np.asarray(coords, dtype=np.float32),
        densities=np.asarray(dens, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int32),
        source=structure_path,
    )
