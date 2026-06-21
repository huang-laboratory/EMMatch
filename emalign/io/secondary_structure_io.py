"""
Secondary-structure helpers for EMBuild scoring mode.

These helpers are intentionally auxiliary: the main structure/domain parsing
semantics live in ``structure_io.py``. STRIDE/DSSP are only used to decorate an
already parsed EMBuild chain with secondary-structure labels when score mode
needs fragment boundaries.
"""

import os
import shutil
import subprocess
import tempfile
from typing import Dict, Optional, Tuple

import numpy as np

try:
    from Bio.PDB import PDBIO
    from Bio.PDB.PDBIO import Select
    from Bio.PDB.DSSP import DSSP
except Exception:
    PDBIO = None
    Select = object
    DSSP = None


def sec_code_to_int(code: str) -> int:
    c = str(code or "").strip()
    if c in {"H", "G", "I"}:
        return 1
    if c in {"E", "B", "b"}:
        return 2
    return 3


def format_residue_id(residue) -> str:
    rid = residue.get_id()
    resseq = int(rid[1])
    icode = str(rid[2]).strip()
    return f"{resseq}{icode}" if icode else str(resseq)


def _parse_stride_output(stride_file: str) -> Dict[Tuple[str, str], int]:
    """
    Parse STRIDE output with Fortran-compatible column interpretation.
    Returns:
        mapping[(resname, residue_id_text)] -> sec_type_int
    """
    out: Dict[Tuple[str, str], int] = {}
    with open(stride_file, "r") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line.startswith("ASG"):
                continue
            if len(line) < 25:
                continue

            res_name = line[5:8].strip()
            res_id = line[11:16].strip()
            if not res_name or not res_id:
                continue

            if len(line) > 15 and line[15] == " ":
                sec_code = line[24] if len(line) > 24 else "C"
            else:
                sec_code = line[25] if len(line) > 25 else (line[24] if len(line) > 24 else "C")
            out[(res_name, res_id)] = sec_code_to_int(sec_code)
    return out


def _stride_exe_resolved(stride_exe: str) -> Optional[str]:
    path = str(stride_exe or "").strip()
    if not path:
        return None
    if os.path.isabs(path) and os.path.exists(path):
        return path
    found = shutil.which(path)
    return found


class _SingleChainSelect(Select):
    def __init__(self, chain_id):
        self.chain_id = chain_id

    def accept_chain(self, chain):  # noqa: D401
        return 1 if str(chain.get_id()) == str(self.chain_id) else 0


def run_stride_for_chain(model, chain_obj, stride_exe: str) -> Dict[Tuple[str, str], int]:
    if PDBIO is None:
        return {}

    exe = _stride_exe_resolved(stride_exe)
    if exe is None:
        return {}

    with tempfile.TemporaryDirectory() as td:
        chain_pdb = os.path.join(td, "chain.pdb")
        stride_out = os.path.join(td, "stride.out")

        io = PDBIO()
        io.set_structure(model)
        io.save(chain_pdb, select=_SingleChainSelect(chain_obj.get_id()))

        cmd = [exe, chain_pdb, f"-f{stride_out}"]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False, timeout=60)
        except Exception:
            return {}

        if (not os.path.exists(stride_out)) or os.path.getsize(stride_out) == 0:
            return {}
        return _parse_stride_output(stride_out)


def build_dssp_map(model, source_path: str, source_type: str, dssp_exe: str = "mkdssp") -> Dict[Tuple[str, str, str], int]:
    """
    Optional compatibility helper for environments that prefer DSSP over STRIDE.

    Returns:
        mapping[(chain_id, resname, residue_id_text)] -> sec_type_int
    """
    if DSSP is None or PDBIO is None:
        return {}

    dssp_input = source_path
    td = None
    try:
        if str(source_type).lower() != "pdb":
            td = tempfile.TemporaryDirectory()
            dssp_input = os.path.join(td.name, "model.pdb")
            io = PDBIO()
            io.set_structure(model)
            io.save(dssp_input)

        dssp = DSSP(model, dssp_input, dssp=dssp_exe)
    except Exception:
        if td is not None:
            td.cleanup()
        return {}

    out: Dict[Tuple[str, str, str], int] = {}
    try:
        for key in dssp.keys():
            chain_id, res_key = key
            try:
                residue = model[str(chain_id)][res_key]
            except Exception:
                continue
            res_name = residue.get_resname().strip()
            res_id = format_residue_id(residue)
            sec_code = dssp[key][2]
            out[(str(chain_id), res_name, res_id)] = sec_code_to_int(sec_code)
    finally:
        if td is not None:
            td.cleanup()
    return out


def assign_chain_sec_strs(
    *,
    model,
    chain_obj,
    chain_id: str,
    residue_keys: list,
    source_path: str,
    source_type: str,
    stride_exe: str = "stride",
    dssp_map: Optional[Dict[Tuple[str, str, str], int]] = None,
    allow_dssp_fallback: bool = True,
    chain_idx: Optional[int] = None,
) -> np.ndarray:
    """
    Assign per-main-chain-atom secondary-structure labels.

    residue_keys:
        list[(resname, residue_id_text)] with main-chain atom order
    """
    sec = np.full((len(residue_keys),), 3, dtype=np.int32)
    if len(residue_keys) == 0:
        return sec

    stride_map = {}
    if model is not None and chain_obj is not None:
        stride_map = run_stride_for_chain(model=model, chain_obj=chain_obj, stride_exe=stride_exe)
    elif str(source_type).lower() == "pdb" and source_path and chain_idx is not None:
        # TER-delimited chains are the canonical EMBuild PDB semantics; when the
        # main reader bypasses Biopython, we can still run STRIDE on the Nth TER
        # chain directly.
        try:
            from emalign.io.pdb_io import run_stride_per_chain

            stride_map, _ok = run_stride_per_chain(source_path, int(chain_idx), stride_exe=stride_exe)
        except Exception:
            stride_map = {}
    if len(stride_map) > 0:
        for i, (res_name, res_id) in enumerate(residue_keys):
            sec[i] = int(stride_map.get((res_name, res_id), 3))
        return sec

    if not allow_dssp_fallback:
        return sec

    dmap = dssp_map or {}
    if len(dmap) > 0:
        for i, (res_name, res_id) in enumerate(residue_keys):
            sec[i] = int(dmap.get((str(chain_id), res_name, res_id), 3))
    return sec
