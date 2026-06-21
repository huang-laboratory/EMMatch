"""
Structure IO for EMBuild custom PDB/mmCIF semantics.

This module owns the main input contract used by search/score pipelines:
- PDB chains are split by TER records rather than generic chain-id semantics.
- REMARK LINK encodes domain connectivity for the current TER-delimited chain.
- mmCIF inputs are parsed through EMBuild-specific atom/link loops instead of a
  generic structure tree, so domain/chain/restraint semantics stay aligned with
  the original embuild_jhe Fortran reader.

Biopython is retained here only for CIF writing helpers.
"""

import os
import shutil
import shlex

import numpy as np

try:
    from Bio.PDB import MMCIFIO
    from Bio.PDB.Structure import Structure as BPStructure
    from Bio.PDB.Model import Model as BPModel
    from Bio.PDB.Chain import Chain as BPChain
    from Bio.PDB.Residue import Residue as BPResidue
    from Bio.PDB.Atom import Atom as BPAtom
except Exception:
    MMCIFIO = None
    BPStructure = None
    BPModel = None
    BPChain = None
    BPResidue = None
    BPAtom = None

from emalign.io.secondary_structure_io import assign_chain_sec_strs
from emalign.utils.class_utils import Chain
from emalign.tools.transforms import rotate_chain_segmentwise, rotate_chain_segmentwise_sym


_WATER_NAMES = {"HOH", "WAT", "SOL"}
_MAINCHAIN_NAMES = {"N", "CA", "C"}
_CHAIN_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def _detect_file_type(path: str) -> str:
    lower = path.lower()
    if lower.endswith(".pdb"):
        return "pdb"
    if lower.endswith(".cif") or lower.endswith(".mmcif"):
        return "cif"
    raise ValueError(f"# [StructureIO] Unsupported file format: {path}")


def _domain_id_from_bfactor_value(value) -> int:
    try:
        return int(round(float(value)))
    except Exception:
        return 0


def _parse_pdb_segment_ids_from_columns(path: str):
    """
    Parse Fortran-style domain id from PDB columns 71:74 keyed by atom serial.
    """
    serial_to_seg = {}
    try:
        with open(path, "r") as f:
            for line in f:
                if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
                    continue
                try:
                    serial = int(line[6:11].strip())
                except Exception:
                    continue
                seg = 0
                if len(line) >= 74:
                    try:
                        seg = int(line[70:74].strip())
                    except Exception:
                        seg = 0
                serial_to_seg[serial] = int(seg)
    except Exception:
        return {}
    return serial_to_seg


def _tokenize_mmcif_line(line: str) -> list[str]:
    try:
        return shlex.split(line, posix=True)
    except Exception:
        return line.split()


def _parse_mmcif_loops(path: str):
    loops = []
    with open(path, "r") as f:
        lines = f.readlines()

    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i].rstrip("\n")
        line = raw.strip()
        if (not line) or line.startswith("#") or line.startswith("data_"):
            i += 1
            continue
        if line != "loop_":
            i += 1
            continue

        i += 1
        headers = []
        while i < n and lines[i].lstrip().startswith("_"):
            headers.append(lines[i].strip())
            i += 1
        if len(headers) == 0:
            continue

        rows = []
        tokens = []
        while i < n:
            raw = lines[i].rstrip("\n")
            stripped = raw.strip()
            if (not stripped) or stripped.startswith("#"):
                i += 1
                if rows or tokens:
                    break
                continue
            if stripped == "loop_" or stripped.startswith("_") or stripped.startswith("data_"):
                break
            if raw.startswith(";"):
                block = [raw[1:]]
                i += 1
                while i < n and not lines[i].startswith(";"):
                    block.append(lines[i].rstrip("\n"))
                    i += 1
                if i < n and lines[i].startswith(";"):
                    i += 1
                tokens.append("\n".join(block))
            else:
                tokens.extend(_tokenize_mmcif_line(raw))
                i += 1

            while len(tokens) >= len(headers):
                rows.append(tokens[:len(headers)])
                tokens = tokens[len(headers):]

        loops.append((headers, rows))
    return loops


def _find_mmcif_loop(path: str, prefix: str):
    prefix = str(prefix)
    for headers, rows in _parse_mmcif_loops(path):
        if len(headers) > 0 and all(h.startswith(prefix) for h in headers):
            return headers, rows
    return [], []


def _loop_rows_to_dicts(headers: list[str], rows: list[list[str]]) -> list[dict]:
    out = []
    for row in rows:
        out.append({h: (row[i] if i < len(row) else "") for i, h in enumerate(headers)})
    return out


def _clean_cif_value(value):
    txt = str(value or "").strip()
    if txt in {"?", "."}:
        return ""
    return txt


def _parse_cif_atom_rows(path: str):
    headers, rows = _find_mmcif_loop(path, "_atom_site.")
    if len(headers) == 0:
        return []
    atom_rows = _loop_rows_to_dicts(headers, rows)

    ext_headers, ext_rows = _find_mmcif_loop(path, "_embuild_atom.")
    ext_by_id = {}
    ext_by_order = {}
    if len(ext_headers) > 0:
        for i, row in enumerate(_loop_rows_to_dicts(ext_headers, ext_rows), start=1):
            aid = _clean_cif_value(row.get("_embuild_atom.id", ""))
            if aid:
                ext_by_id[str(aid)] = row
            ext_by_order[i] = row

    out = []
    for i, row in enumerate(atom_rows, start=1):
        group = _clean_cif_value(row.get("_atom_site.group_PDB", "ATOM")) or "ATOM"
        if group not in {"ATOM", "HETATM"}:
            continue
        ext = ext_by_id.get(_clean_cif_value(row.get("_atom_site.id", "")), ext_by_order.get(i, {}))

        atom_name = _clean_cif_value(row.get("_atom_site.auth_atom_id", row.get("_atom_site.label_atom_id", "")))
        res_name = _clean_cif_value(row.get("_atom_site.auth_comp_id", row.get("_atom_site.label_comp_id", "")))
        chain_id = _clean_cif_value(row.get("_atom_site.auth_asym_id", row.get("_atom_site.label_asym_id", "")))
        chain_ext = _clean_cif_value(ext.get("_embuild_atom.chain_id", ""))
        resseq = _clean_cif_value(row.get("_atom_site.auth_seq_id", row.get("_atom_site.label_seq_id", "")))
        ins = _clean_cif_value(row.get("_atom_site.pdbx_PDB_ins_code", ""))
        res_id = f"{resseq}{ins}" if ins else resseq

        out.append(
            {
                "row_index": i,
                "group": group,
                "atom_name": atom_name,
                "res_name": res_name,
                "chain_id": chain_id or chain_ext or "A",
                "chain_key": chain_ext or chain_id or "A",
                "res_id": res_id,
                "x": float(_clean_cif_value(row.get("_atom_site.Cartn_x", "0")) or 0.0),
                "y": float(_clean_cif_value(row.get("_atom_site.Cartn_y", "0")) or 0.0),
                "z": float(_clean_cif_value(row.get("_atom_site.Cartn_z", "0")) or 0.0),
                "occupancy": float(_clean_cif_value(row.get("_atom_site.occupancy", "1")) or 1.0),
                "bfactor": float(_clean_cif_value(row.get("_atom_site.B_iso_or_equiv", "0")) or 0.0),
                "element": _clean_cif_value(row.get("_atom_site.type_symbol", "")),
                "seg_ext": _clean_cif_value(ext.get("_embuild_atom.segment_id", "")),
                "frag_ext": _clean_cif_value(ext.get("_embuild_atom.frag_id", "")),
            }
        )
    return out


def _parse_cif_struct_conn_links(path: str):
    headers, rows = _find_mmcif_loop(path, "_struct_conn.")
    if len(headers) == 0:
        return []

    links = []
    for row in _loop_rows_to_dicts(headers, rows):
        chain1 = _clean_cif_value(row.get("_struct_conn.ptnr1_auth_asym_id", row.get("_struct_conn.ptnr1_label_asym_id", "")))
        chain2 = _clean_cif_value(row.get("_struct_conn.ptnr2_auth_asym_id", row.get("_struct_conn.ptnr2_label_asym_id", "")))
        res1 = _clean_cif_value(row.get("_struct_conn.ptnr1_auth_seq_id", row.get("_struct_conn.ptnr1_label_seq_id", "")))
        res2 = _clean_cif_value(row.get("_struct_conn.ptnr2_auth_seq_id", row.get("_struct_conn.ptnr2_label_seq_id", "")))
        ins1 = _clean_cif_value(row.get("_struct_conn.pdbx_ptnr1_PDB_ins_code", ""))
        ins2 = _clean_cif_value(row.get("_struct_conn.pdbx_ptnr2_PDB_ins_code", ""))
        if not chain1 or not chain2 or not res1 or not res2:
            continue
        if ins1:
            res1 = f"{res1}{ins1}"
        if ins2:
            res2 = f"{res2}{ins2}"
        links.append(
            {
                "chain1_idx": None,
                "chain2_idx": None,
                "chain1_id": chain1,
                "chain2_id": chain2,
                "res1": res1,
                "res2": res2,
                "seg1": 0,
                "seg2": 0,
            }
        )
    return links


def _split_resseq_icode(res_id_text: str):
    s = str(res_id_text or "").strip()
    if not s:
        return 1, " "
    if s[-1].isalpha() and len(s) >= 2:
        try:
            return int(s[:-1]), s[-1]
        except Exception:
            pass
    try:
        return int(s), " "
    except Exception:
        digits = "".join(ch for ch in s if ch.isdigit() or ch == "-")
        icode = " "
        for ch in s:
            if ch.isalpha():
                icode = ch
                break
        try:
            return int(digits), icode
        except Exception:
            return 1, icode


def write_points_as_pdb(filename, atom_pos, res_type=None, bfactor=None, ter=True, final_ter=False):
    restypes_3 = [
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    ]

    if atom_pos.ndim == 2 and atom_pos.shape[-1] == 3:
        atom_names = [" CA "]
        atom_pos = atom_pos[:, None, :]
    elif atom_pos.ndim == 3 and atom_pos.shape[-1] == 3 and atom_pos.shape[1] == 1:
        atom_names = [" CA "]
    elif atom_pos.ndim == 3 and atom_pos.shape[-1] == 3 and atom_pos.shape[1] >= 3:
        atom_names = [" N  ", " CA ", " C  "]
        atom_pos = atom_pos[:, :3, :]
    else:
        raise ValueError(f"# [StructureIO] atom_pos shape error: {atom_pos.shape}")

    if np.any(np.isnan(atom_pos)):
        raise ValueError("# [StructureIO] atom_pos contains NaN")

    if res_type is None:
        res_type = np.zeros(len(atom_pos), dtype=np.int32)
    if bfactor is None:
        bfactor = np.ones(len(atom_pos), dtype=np.float32) * 100.0

    n_res = 1
    n_atom = 1
    with open(filename, "w") as f:
        for i in range(len(atom_pos)):
            residue = atom_pos[i]
            residue_type = restypes_3[int(res_type[i])]
            for k in range(len(residue)):
                atom_name = atom_names[k]
                f.write(
                    "ATOM  {:>5d} {:4s} {:3s}{:>2s}{:>4d}    {:>8.3f}{:>8.3f}{:>8.3f}{:>6.2f}{:>6.2f}\n".format(
                        n_atom if n_atom <= 99999 else 99999,
                        atom_name,
                        residue_type,
                        "A",
                        n_res if n_res <= 9999 else 9999,
                        residue[k][0],
                        residue[k][1],
                        residue[k][2],
                        1.0,
                        bfactor[i],
                    )
                )
                n_atom += 1
            n_res += 1
            if ter:
                f.write("TER\n")
        if final_ter:
            f.write("TER\n")


def parse_ldps(filename):
    file_type = _detect_file_type(filename)
    coords = []
    dens = []
    if file_type == "pdb":
        with open(filename, "r") as f:
            for line in f:
                if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
                    continue
                coords.append(
                    [
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                    ]
                )
                dens.append(float(line[60:66]))
    else:
        for row in _parse_cif_atom_rows(filename):
            coords.append([row["x"], row["y"], row["z"]])
            dens.append(float(row["bfactor"]))

    if len(coords) == 0:
        raise ValueError(f"# [StructureIO] No atoms found in LDPS file: {filename}")
    return np.asarray(coords, dtype=np.float32).T, np.asarray(dens, dtype=np.float32)


def _parse_pdb_remark_links(path: str):
    links = []
    chain_idx = 1
    with open(path, "r") as f:
        for line in f:
            if line.startswith("TER"):
                chain_idx += 1
            elif line.startswith("REMARK LINK"):
                # Fortran format: '("REMARK LINK", 2i6, 2i3)'.
                rid1 = line[12:17].strip()
                rid2 = line[18:23].strip()
                seg1 = 0
                seg2 = 0
                try:
                    seg1 = int(line[24:27].strip())
                    seg2 = int(line[27:30].strip())
                except Exception:
                    pass

                link = {
                    "chain1_idx": chain_idx,
                    "chain2_idx": chain_idx,
                    "chain1_id": None,
                    "chain2_id": None,
                    "res1": rid1,
                    "res2": rid2,
                    "seg1": seg1,
                    "seg2": seg2,
                }

                # Optional extended tail for cross-chain constraints in Python port:
                # REMARK LINK <res1> <res2> <seg1> <seg2> <chain1> <chain2>
                #
                # The Fortran path interprets REMARK LINK in the context of the
                # current TER-delimited chain. We keep that as the default and
                # only honor the extra tail when it clearly encodes a cross-chain
                # link; same-chain tails like "... 1 1" remain attached to the
                # current TER chain rather than chain #1 globally.
                toks = line.split()
                if len(toks) >= 8:
                    t6, t7 = toks[-2], toks[-1]
                    if t6.isdigit() and t7.isdigit():
                        i6 = int(t6)
                        i7 = int(t7)
                        if i6 != i7:
                            link["chain1_idx"] = i6
                            link["chain2_idx"] = i7
                    else:
                        if str(t6) != str(t7):
                            link["chain1_id"] = t6
                            link["chain2_id"] = t7
                            link["chain1_idx"] = None
                            link["chain2_idx"] = None
                links.append(link)
    return links


def _iter_pdb_ter_chain_blocks(path: str):
    """
    Yield TER-delimited ATOM/HETATM blocks from a PDB file.

    We intentionally do not trust the PDB chain-id column here because some
    AlphaFold examples reuse the same chain id after TER and rely on TER as the
    true chain boundary, matching the original Fortran reader.
    """
    current = []
    with open(path, "r") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if line.startswith(("ATOM  ", "HETATM")):
                current.append(line)
            elif line.startswith("TER"):
                if current:
                    yield current
                    current = []
            elif line.startswith("END"):
                break
    if current:
        yield current


def _domain_id_from_pdb_line(line: str, *, domain_id_policy: str, pdb_serial_to_seg: dict) -> int:
    pol = str(domain_id_policy or "auto").lower()
    if pol not in {"auto", "fortran_pdb_columns", "bfactor"}:
        pol = "auto"

    seg_col = 0
    if len(line) >= 74:
        try:
            seg_col = int(line[70:74].strip())
        except Exception:
            seg_col = 0
    if seg_col <= 0:
        try:
            serial = int(line[6:11].strip())
        except Exception:
            serial = 0
        seg_col = int(pdb_serial_to_seg.get(serial, 0)) if serial > 0 else 0

    try:
        seg_bf = int(round(float(line[60:66].strip())))
    except Exception:
        seg_bf = 0

    if pol == "bfactor":
        return seg_bf
    if pol == "fortran_pdb_columns":
        return seg_col if seg_col > 0 else seg_bf
    if seg_col > 0:
        return seg_col
    return seg_bf


def _domain_id_from_cif_row(row: dict, *, domain_id_policy: str) -> int:
    pol = str(domain_id_policy or "auto").lower()
    if pol not in {"auto", "fortran_pdb_columns", "bfactor"}:
        pol = "auto"

    seg_ext = _domain_id_from_bfactor_value(row.get("seg_ext", 0))
    seg_bf = _domain_id_from_bfactor_value(row.get("bfactor", 0))

    if pol == "bfactor":
        return seg_bf
    if seg_ext > 0:
        return seg_ext
    return seg_bf


def _group_cif_chain_rows(atom_rows: list[dict]) -> list[tuple[str, list[dict]]]:
    groups = []
    current_key = None
    current_rows = []
    for row in atom_rows:
        key = str(row.get("chain_key", "") or row.get("chain_id", "") or "A")
        if current_key is None:
            current_key = key
        if key != current_key:
            if current_rows:
                groups.append((current_key, current_rows))
            current_key = key
            current_rows = []
        current_rows.append(row)
    if current_rows:
        groups.append((current_key, current_rows))
    return groups


def _collect_restraint_links(path: str, file_type: str):
    """
    Collect restraint links into a unified dict list.

    Unified internal fields:
    - chain1_idx/chain2_idx: optional 1-based chain index
    - chain1_id/chain2_id: optional chain id label
    - res1/res2: residue id text (auth seq + insertion code if present)
    - seg1/seg2: optional 1-based domain id

    Source policy:
    - PDB     -> REMARK LINK
    - mmCIF   -> _struct_conn
    """
    if file_type == "pdb":
        return _parse_pdb_remark_links(path)
    return _parse_cif_struct_conn_links(path)


def _build_default_adj(segment_numbers_1based: np.ndarray, n_segments: int) -> np.ndarray:
    adj = np.zeros((n_segments, n_segments), dtype=np.int32)
    if n_segments <= 1:
        return adj
    present = np.unique(segment_numbers_1based.astype(np.int32))
    present = present[present > 0]
    present.sort()
    for i in range(len(present) - 1):
        a = int(present[i]) - 1
        b = int(present[i + 1]) - 1
        if 0 <= a < n_segments and 0 <= b < n_segments:
            adj[a, b] = 1
            adj[b, a] = 1
    return adj


def _build_frag_numbers(segment_numbers_1based: np.ndarray, sec_strs: np.ndarray = None) -> np.ndarray:
    """
    Fortran score-mode frag definition:
    - New fragment starts when segment id changes OR sec_str changes.
    """
    seg = np.asarray(segment_numbers_1based, dtype=np.int32).reshape(-1)
    if seg.size == 0:
        return np.zeros((0,), dtype=np.int32)
    use_sec = sec_strs is not None and len(sec_strs) == len(seg)
    sec = np.asarray(sec_strs, dtype=np.int32).reshape(-1) if use_sec else None
    frag = np.ones((seg.size,), dtype=np.int32)
    curr = 1
    for i in range(1, seg.size):
        seg_change = int(seg[i]) != int(seg[i - 1])
        sec_change = use_sec and (int(sec[i]) != int(sec[i - 1]))
        if seg_change or sec_change:
            curr += 1
        frag[i] = curr
    return frag


def read_ncs_spec(file_name_ncs: str, chains: list):
    """
    Fortran mapping:
    - pdbio.f90 :: read_ncs
    Input .ncs_spec format:
      new_ncs_group
      new_operator
      rota_matrix ...
      rota_matrix ...
      rota_matrix ...
      tran_orth   ...
    """
    groups = []
    current_group = None
    current_operator = None

    with open(file_name_ncs, "r") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("new_ncs_group"):
                current_group = []
                groups.append(current_group)
                current_operator = None
            elif line.startswith("new_operator"):
                if current_group is None:
                    current_group = []
                    groups.append(current_group)
                current_operator = np.zeros((4, 3), dtype=np.float32)
                current_group.append(current_operator)
            elif line.startswith("rota_matrix"):
                if current_operator is None:
                    raise ValueError("# [ReadNCS] NCS record corrupted: rota_matrix before new_operator")
                vals = [float(x) for x in line.split()[1:4]]
                row = int(np.sum(np.abs(current_operator[0:3]).sum(axis=1) > 0))
                if row > 2:
                    raise ValueError("# [ReadNCS] NCS record corrupted: too many rota_matrix lines")
                current_operator[row, :] = np.asarray(vals, dtype=np.float32)
            elif line.startswith("tran_orth"):
                if current_operator is None:
                    raise ValueError("# [ReadNCS] NCS record corrupted: tran_orth before new_operator")
                vals = [float(x) for x in line.split()[1:4]]
                current_operator[3, :] = np.asarray(vals, dtype=np.float32)

    if len(groups) == 0:
        raise ValueError(f"# [ReadNCS] No NCS group found in file: {file_name_ncs}")

    if len(groups) != len(chains):
        if len(groups) == 1:
            groups = groups * len(chains)
            print(f"# [ReadNCS] Warning: replicate one NCS group to {len(chains)} chains")
        else:
            raise ValueError(
                f"# [ReadNCS] Number of NCS groups ({len(groups)}) != number of chains ({len(chains)})"
            )

    eye = np.eye(3, dtype=np.float32)
    for i, (ops, chain) in enumerate(zip(groups, chains), start=1):
        if len(ops) <= 1:
            raise ValueError(f"# [ReadNCS] Group #{i} must have >1 operator")
        op0 = ops[0]
        if not (np.allclose(op0[0:3, :], eye, atol=1e-4) and np.allclose(op0[3, :], 0.0, atol=1e-4)):
            raise ValueError(f"# [ReadNCS] First operator in group #{i} must be identity")

        mats = np.stack(ops, axis=2).astype(np.float32, copy=False)  # (4,3,n_syms)
        chain.use_sym = True
        chain.n_syms = mats.shape[2]
        chain.sym_mats = mats
        print(f"# [ReadNCS] Chain #{i:02d}: {chain.n_syms} symmetry operators")


def _validate_chain_connectivity(chain_idx_1based: int, adj: np.ndarray):
    n = int(adj.shape[0])
    if n <= 1:
        return
    visited = np.zeros((n,), dtype=bool)
    queue = [0]
    visited[0] = True
    while queue:
        cur = queue.pop(0)
        nbrs = np.where(adj[cur] == 1)[0]
        for j in nbrs:
            if not visited[j]:
                visited[j] = True
                queue.append(int(j))
    if not np.all(visited):
        raise ValueError(f"# [ReadStructure] There are island domains in chain #{chain_idx_1based:02d}")


def _build_unique_chain_id_map(chains: list) -> dict:
    counts = {}
    for i, c in enumerate(chains):
        cid = str(getattr(c, "raw_chain_id", "") or "")
        counts.setdefault(cid, []).append(i)
    out = {}
    for cid, idxs in counts.items():
        if cid and len(idxs) == 1:
            out[cid] = int(idxs[0])
    return out


def _resolve_link_chain_index(link: dict, side: int, chain_id_to_index: dict):
    if side == 1:
        idx = link.get("chain1_idx", None)
        cid = link.get("chain1_id", None)
    else:
        idx = link.get("chain2_idx", None)
        cid = link.get("chain2_id", None)

    # Prefer explicit chain id first (stable across TER placement),
    # then fallback to numeric chain index.
    if cid is not None:
        hit = chain_id_to_index.get(str(cid), None)
        if hit is not None:
            return hit
    if idx is not None:
        try:
            ii = int(idx) - 1
            if ii >= 0:
                return ii
        except Exception:
            pass
    return None


def _lookup_restraint_atom_idx(chain, residue_id_text: str, segment_id: int = 0) -> int:
    rid = str(residue_id_text or "").strip()
    if not rid:
        return 0
    seg_map = getattr(chain, "_residue_to_segment", {})
    if int(segment_id) > 0 and int(seg_map.get(rid, 0)) != int(segment_id):
        return 0
    ca_map = getattr(chain, "_residue_to_ca_atom", {})
    if rid in ca_map:
        return int(ca_map[rid])
    first_map = getattr(chain, "_residue_to_main_atom", {})
    if rid in first_map:
        return int(first_map[rid])
    return 0


def read_structure(
    file_name: str,
    score_mode: bool = False,
    stride_path: str = "stride",
    dssp_exe: str = "mkdssp",
    domain_id_policy: str = "auto",
    restraint_mode: str = "enhanced",
    strict_fortran: bool = False,
):
    """
    Unified PDB/mmCIF reader for search_best_structure and score pipelines.

    Returns:
        chains: list[Chain]
        restraints: (4, n_restraints), int32, 1-based
            [atom_i, atom_j, chain_i, chain_j]

    Restraint normalization:
    - PDB REMARK LINK and mmCIF _struct_conn are mapped to the same internal
      representation and final array layout.
    - For chain routing, explicit chain id has higher priority than numeric
      chain index; this avoids TER-dependent ambiguity.
    - Output restraint array is deduplicated and sorted for deterministic behavior.
    - strict_fortran=True:
        * PDB domain ids prefer columns 71:74 when requested by domain_id_policy.
        * cross-chain restraints are disabled when restraint_mode='strict_fortran'.
        * default sequential-domain adjacency fallback is disabled.
    """
    file_type = _detect_file_type(file_name)

    restraint_mode = str(restraint_mode or "enhanced").lower()
    if restraint_mode not in {"strict_fortran", "enhanced"}:
        restraint_mode = "enhanced"

    if score_mode and strict_fortran:
        stride_txt = str(stride_path or "").strip()
        stride_hit = shutil.which(stride_txt) if stride_txt else None
        if stride_hit is None:
            if (not stride_txt) or (not os.path.exists(stride_txt)):
                raise ValueError(f"# [ReadStructure] STRIDE not found in path '{stride_path}' (strict_fortran mode)")

    pdb_seg_map = _parse_pdb_segment_ids_from_columns(file_name) if file_type == "pdb" else {}
    links = _collect_restraint_links(file_name, file_type)

    atom_index_1based = 0
    chains = []
    if file_type == "pdb":
        chain_iter = list(_iter_pdb_ter_chain_blocks(file_name))
    else:
        chain_iter = _group_cif_chain_rows(_parse_cif_atom_rows(file_name))

    for c_idx, chain in enumerate(chain_iter, start=1):
        c = Chain(c_idx)
        if file_type == "pdb":
            chain_lines = chain
            c.raw_chain_id = (chain_lines[0][21:22].strip() if len(chain_lines) > 0 else "") or str(c_idx)
        else:
            c.raw_chain_id, chain_rows = chain
            chain_lines = None

        main_coords = []
        main_res_nums = []
        main_seg_nums = []
        main_res_texts = []
        main_res_names = []
        main_atom_names = []

        full_coords = []
        full_seg_nums = []
        full_res_nums = []
        full_records = []

        residue_counter = 0
        ill = False

        residue_to_segment = {}
        residue_to_main_atom = {}
        residue_to_ca_atom = {}

        if file_type == "pdb":
            prev_res_key = None
            current_resname = ""
            current_resid_text = ""
            for line in chain_lines:
                resname = line[17:20].strip()
                if resname in _WATER_NAMES:
                    continue

                res_key = line[17:27]
                if res_key != prev_res_key:
                    residue_counter += 1
                    current_resname = resname
                    current_resid_text = line[22:27].strip()
                    prev_res_key = res_key

                atom_index_1based += 1
                aname = line[12:16].strip()
                coord = np.asarray(
                    [
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                    ],
                    dtype=np.float32,
                )
                seg_id = _domain_id_from_pdb_line(
                    line,
                    domain_id_policy=domain_id_policy,
                    pdb_serial_to_seg=pdb_seg_map,
                )
                if seg_id <= 0:
                    ill = True
                    seg_id = 1

                full_coords.append(coord)
                full_seg_nums.append(seg_id)
                full_res_nums.append(residue_counter)
                full_records.append(
                    {
                        "atom_name": aname,
                        "res_name": current_resname,
                        "res_id": current_resid_text,
                        "element": line[76:78].strip() or (aname[0] if aname else "C"),
                    }
                )

                if aname in _MAINCHAIN_NAMES:
                    main_coords.append(coord)
                    main_res_nums.append(residue_counter)
                    main_seg_nums.append(seg_id)
                    main_res_texts.append(current_resid_text)
                    main_res_names.append(current_resname)
                    main_atom_names.append(aname)

                    idx1 = len(main_coords)
                    if current_resid_text not in residue_to_main_atom:
                        residue_to_main_atom[current_resid_text] = idx1
                    if aname == "CA" and current_resid_text not in residue_to_ca_atom:
                        residue_to_ca_atom[current_resid_text] = idx1
                    if current_resid_text not in residue_to_segment:
                        residue_to_segment[current_resid_text] = int(seg_id)
        else:
            prev_res_id = None
            current_resname = ""
            current_resid_text = ""
            for row in chain_rows:
                resname = str(row["res_name"]).strip()
                if resname in _WATER_NAMES:
                    continue

                resid_text = str(row["res_id"]).strip()
                if resid_text != prev_res_id:
                    residue_counter += 1
                    current_resname = resname
                    current_resid_text = resid_text
                    prev_res_id = resid_text

                atom_index_1based += 1
                aname = str(row["atom_name"]).strip()
                coord = np.asarray([row["x"], row["y"], row["z"]], dtype=np.float32)
                seg_id = _domain_id_from_cif_row(row, domain_id_policy=domain_id_policy)
                if seg_id <= 0:
                    ill = True
                    seg_id = 1

                full_coords.append(coord)
                full_seg_nums.append(seg_id)
                full_res_nums.append(residue_counter)
                full_records.append(
                    {
                        "atom_name": aname,
                        "res_name": current_resname,
                        "res_id": current_resid_text,
                        "element": str(row.get("element", "")).strip() or (aname[0] if aname else "C"),
                    }
                )

                if aname in _MAINCHAIN_NAMES:
                    main_coords.append(coord)
                    main_res_nums.append(residue_counter)
                    main_seg_nums.append(seg_id)
                    main_res_texts.append(current_resid_text)
                    main_res_names.append(current_resname)
                    main_atom_names.append(aname)

                    idx1 = len(main_coords)
                    if current_resid_text not in residue_to_main_atom:
                        residue_to_main_atom[current_resid_text] = idx1
                    if aname == "CA" and current_resid_text not in residue_to_ca_atom:
                        residue_to_ca_atom[current_resid_text] = idx1
                    if current_resid_text not in residue_to_segment:
                        residue_to_segment[current_resid_text] = int(seg_id)

        if len(main_coords) == 0:
            continue

        c.is_ill = bool(ill)
        c.n_atoms = len(main_coords)
        c.n_residues = int(sum(1 for a in main_atom_names if a == "CA"))
        c.coords = np.asarray(main_coords, dtype=np.float32).T
        c.residue_numbers = np.asarray(main_res_nums, dtype=np.int32)
        c.segment_numbers = np.asarray(main_seg_nums, dtype=np.int32)
        c.n_segments = int(max(np.max(c.segment_numbers), 1))

        if score_mode:
            residue_keys = list(zip(main_res_names, main_res_texts))
            c.sec_strs = assign_chain_sec_strs(
                model=None,
                chain_obj=None,
                chain_id=c.raw_chain_id,
                residue_keys=residue_keys,
                source_path=file_name,
                source_type=file_type,
                stride_exe=stride_path,
                dssp_map=None,
                allow_dssp_fallback=(not strict_fortran),
                chain_idx=c_idx,
            )
        else:
            c.sec_strs = np.full((c.n_atoms,), 3, dtype=np.int32)

        c.frag_numbers = _build_frag_numbers(c.segment_numbers, c.sec_strs if score_mode else None)
        c.n_frags = int(np.max(c.frag_numbers)) if c.frag_numbers.size > 0 else 0

        c.weights = np.ones((c.n_atoms,), dtype=np.float32)
        c.adj_mat = np.zeros((c.n_segments, c.n_segments), dtype=np.int32)
        c.is_assigned = False
        c.n_solutions = 0
        c.solution = None
        c.solutions = None
        c.calculate_centroid()
        c.centriod = c.centroid.copy()

        c.all_atom_coords = np.asarray(full_coords, dtype=np.float32).T
        c.all_atom_segment_numbers = np.asarray(full_seg_nums, dtype=np.int32)
        c.all_atom_residue_numbers = np.asarray(full_res_nums, dtype=np.int32)
        c.all_atom_records = full_records

        residue_to_frag = {}
        for rr, ff in zip(c.residue_numbers.tolist(), c.frag_numbers.tolist()):
            if rr not in residue_to_frag:
                residue_to_frag[rr] = ff
        c.all_atom_frag_numbers = np.asarray(
            [residue_to_frag.get(int(rr), 1) for rr in c.all_atom_residue_numbers.tolist()],
            dtype=np.int32,
        )

        c._residue_to_segment = dict(residue_to_segment)
        c._residue_to_main_atom = dict(residue_to_main_atom)
        c._residue_to_ca_atom = dict(residue_to_ca_atom)

        chains.append(c)

    n_chains = len(chains)
    chain_id_to_index = _build_unique_chain_id_map(chains)
    has_intra_link = [False for _ in range(n_chains)]
    intra_link_pairs = [set() for _ in range(n_chains)]
    restraints = []

    for link in links:
        ci = _resolve_link_chain_index(link, side=1, chain_id_to_index=chain_id_to_index)
        cj = _resolve_link_chain_index(link, side=2, chain_id_to_index=chain_id_to_index)
        if ci is None or cj is None:
            continue
        if ci < 0 or cj < 0 or ci >= n_chains or cj >= n_chains:
            continue

        res1 = str(link.get("res1", "")).strip()
        res2 = str(link.get("res2", "")).strip()
        seg1 = int(link.get("seg1", 0) or 0)
        seg2 = int(link.get("seg2", 0) or 0)

        if ci == cj:
            c = chains[ci]
            if seg1 <= 0 and res1:
                seg1 = int(c._residue_to_segment.get(res1, 0))
            if seg2 <= 0 and res2:
                seg2 = int(c._residue_to_segment.get(res2, 0))
            if seg1 <= 0 or seg2 <= 0:
                continue
            if not (1 <= seg1 <= int(c.n_segments) and 1 <= seg2 <= int(c.n_segments)):
                raise ValueError(f"# [ReadStructure] Domain #{seg1}/{seg2} from chain #{ci + 1:02d} is out of range")
            c.adj_mat[seg1 - 1, seg2 - 1] = 1
            c.adj_mat[seg2 - 1, seg1 - 1] = 1
            has_intra_link[ci] = True
            pair = (min(int(seg1), int(seg2)), max(int(seg1), int(seg2)))
            intra_link_pairs[ci].add(pair)
            continue

        if restraint_mode == "strict_fortran":
            # Fortran executable path currently zeros n_restraints in read_pdb.
            continue

        ia = _lookup_restraint_atom_idx(chains[ci], res1, seg1)
        ib = _lookup_restraint_atom_idx(chains[cj], res2, seg2)
        if ia > 0 and ib > 0:
            restraints.append((ia, ib, ci + 1, cj + 1))

    for i, c in enumerate(chains, start=1):
        default_adj_applied = False
        if int(c.n_segments) <= 1:
            c.adj_source = "single_domain"
            c.remark_link_pairs = []
            c.n_remark_link_pairs = 0
            c.n_adj_edges = 0
            continue
        if (not strict_fortran) and (not has_intra_link[i - 1]):
            c.adj_mat = _build_default_adj(c.segment_numbers, c.n_segments)
            default_adj_applied = True
        _validate_chain_connectivity(i, c.adj_mat)
        c.remark_link_pairs = sorted(list(intra_link_pairs[i - 1]))
        c.n_remark_link_pairs = int(len(c.remark_link_pairs))
        c.n_adj_edges = int(np.sum(c.adj_mat, dtype=np.int64) // 2)
        if c.n_remark_link_pairs > 0:
            c.adj_source = "remark_link"
        elif default_adj_applied:
            c.adj_source = "sequential_fallback"
        else:
            c.adj_source = "none"

    if len(restraints) > 0:
        uniq = sorted(set(restraints))
        restraints_arr = np.asarray(uniq, dtype=np.int32).T
    else:
        restraints_arr = np.zeros((4, 0), dtype=np.int32)
    return chains, restraints_arr


def write_fitted_structure_pdb(
    file_name_input: str,
    chains: list,
    output_path: str,
    origin: np.ndarray = None,
):
    """
    Write fitted structure as PDB.
    Notes:
    - Domain id is written both to PDB B-factor and to the Fortran-style
      tail columns (frag/segment), so round-trips can preserve either policy.
    - If a chain is not assigned, it is skipped.
    """
    if origin is None:
        origin = np.zeros((3,), dtype=np.float32)
    else:
        origin = np.asarray(origin, dtype=np.float32).reshape(3)

    serial = 1
    chain_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    with open(output_path, "w") as f:
        out_chain_idx = 0
        for c in chains:
            if not getattr(c, "is_assigned", False):
                continue
            if c.solution is None:
                continue

            n_segments = int(c.n_segments)
            if c.solution.shape[0] >= 6:
                sol = c.solution[:6, :n_segments]
            else:
                sol = c.solution[:, :6].T

            coords = np.asarray(c.all_atom_coords, dtype=np.float32)
            seg_nums = np.asarray(c.all_atom_segment_numbers, dtype=np.int32)
            frag_nums = np.asarray(
                getattr(c, "all_atom_frag_numbers", np.ones((coords.shape[1],), dtype=np.int32)),
                dtype=np.int32,
            ).reshape(-1)
            coords_fit = rotate_chain_segmentwise(
                coords=coords,
                segment_numbers=seg_nums,
                solution=sol,
                centroid=np.asarray(c.centroid, dtype=np.float32),
            )

            coords_to_write = [coords_fit]
            if getattr(c, "use_sym", False) and getattr(c, "n_syms", 0) > 1 and getattr(c, "sym_mats", None) is not None:
                coords_sym = rotate_chain_segmentwise_sym(
                    coords=coords,
                    segment_numbers=seg_nums,
                    solution=sol,
                    centroid=np.asarray(c.centroid, dtype=np.float32),
                    sym_mats=np.asarray(c.sym_mats, dtype=np.float32),
                    n_syms=int(c.n_syms),
                    origin=origin,
                )
                n_atoms = coords.shape[1]
                coords_to_write = [coords_sym[:, k * n_atoms:(k + 1) * n_atoms] for k in range(int(c.n_syms))]

            for xyz in coords_to_write:
                chain_char = chain_letters[out_chain_idx % len(chain_letters)]
                out_chain_idx += 1
                last_res_name = "UNK"
                last_res_id = 1
                for i, rec in enumerate(c.all_atom_records):
                    element = str(rec.get("element", "")).strip()[:2]
                    if len(element) == 0:
                        atom_txt = str(rec.get("atom_name", "")).strip()
                        element = (atom_txt[:1] if len(atom_txt) > 0 else "X")
                    last_res_name = str(rec.get("res_name", "UNK"))
                    last_res_id = rec.get("res_id", i + 1)
                    line = _format_pdb_atom_line(
                        serial=serial,
                        atom_name=rec.get("atom_name", "X"),
                        res_name=rec.get("res_name", "UNK"),
                        chain_id=chain_char,
                        res_id=rec.get("res_id", i + 1),
                        x=float(xyz[0, i]),
                        y=float(xyz[1, i]),
                        z=float(xyz[2, i]),
                        occupancy=1.00,
                        bfactor=float(seg_nums[i]),
                        frag_id=int(frag_nums[i]),
                        seg_id=int(seg_nums[i]),
                        element=element,
                        record="ATOM",
                    )
                    f.write(line + "\n")
                    serial += 1
                f.write(
                    _format_pdb_ter_line(
                        serial=serial,
                        res_name=last_res_name,
                        chain_id=chain_char,
                        res_id=last_res_id,
                    )
                    + "\n"
                )
                serial += 1
        f.write("END\n")


def _build_bp_structure_from_rows(rows: list):
    if BPStructure is None:
        raise ImportError("# [StructureIO] Biopython is required for CIF output")

    st = BPStructure("emalign")
    model = BPModel(0)
    st.add(model)

    chain_map = {}
    residue_map = {}
    serial = 1
    for row in rows:
        cid = str(row["chain_id"])[:1] if str(row["chain_id"]) else "A"
        if cid not in chain_map:
            ch = BPChain(cid)
            model.add(ch)
            chain_map[cid] = ch
        ch = chain_map[cid]

        resseq, icode = _split_resseq_icode(row["res_id"])
        resname = str(row["res_name"])[:3].upper()
        rkey = (cid, int(resseq), str(icode), resname)
        if rkey not in residue_map:
            res = BPResidue((" ", int(resseq), str(icode) if str(icode).strip() else " "), resname, " ")
            ch.add(res)
            residue_map[rkey] = res
        res = residue_map[rkey]

        atom_name = str(row["atom_name"]).strip()[:4]
        fullname = atom_name.rjust(4)
        atom_id = atom_name.strip() or "X"
        if atom_id in res.child_dict:
            serial += 1
            atom_id = f"{atom_id[:2]}{serial % 100:02d}"
            fullname = atom_id.rjust(4)

        atom = BPAtom(
            atom_id,
            np.asarray([row["x"], row["y"], row["z"]], dtype=np.float32),
            float(row.get("bfactor", 0.0)),
            float(row.get("occupancy", 1.0)),
            " ",
            fullname,
            int(serial),
            element=(str(row.get("element", "")).strip() or "C")[:2],
        )
        res.add(atom)
        serial += 1
    return st


def _format_pdb_atom_name(atom_name: str, element: str) -> str:
    """
    Format atom name into columns 13-16 of PDB ATOM/HETATM.
    """
    name = str(atom_name or "").strip()[:4]
    if len(name) == 0:
        name = "X"
    elem = str(element or "").strip().upper()[:2]

    if len(name) >= 4:
        return name[:4]
    if name[0].isdigit():
        return name.ljust(4)
    # PDB atom-name alignment:
    # - one-letter element atoms are shifted by one column: " N  ", " CA ", " OXT"
    # - two-letter element atoms are left aligned in 13-16.
    if len(elem) == 2:
        return name.ljust(4)
    return f" {name:<3s}"[:4]


def _format_pdb_atom_line(
    *,
    serial: int,
    atom_name: str,
    res_name: str,
    chain_id: str,
    res_id,
    x: float,
    y: float,
    z: float,
    occupancy: float,
    bfactor: float,
    frag_id: int,
    seg_id: int,
    element: str,
    record: str = "ATOM",
) -> str:
    """
    Build a strict 80-column PDB ATOM/HETATM line.
    Custom EMBuild fields:
    - frag_id in cols 67-70
    - seg_id in cols 71-74 (domain id)
    - element in cols 77-78
    """
    resseq, icode = _split_resseq_icode(res_id)
    atom_field = _format_pdb_atom_name(atom_name, element)
    res_field = str(res_name or "UNK").strip()[:3].rjust(3)
    chain_char = (str(chain_id)[:1] if str(chain_id) else "A")
    elem = str(element or "").strip()[:2].upper()
    if len(elem) == 0:
        elem = (atom_field.strip()[:1] or "X")
    elem_field = elem.rjust(2)

    line = (
        f"{str(record)[:6]:<6}{int(serial):5d} "
        f"{atom_field:4s} "
        f"{res_field:>3s} "
        f"{chain_char:1s}"
        f"{int(resseq):4d}"
        f"{str(icode)[:1] if str(icode).strip() else ' ':1s}"
        f"   "
        f"{float(x):8.3f}{float(y):8.3f}{float(z):8.3f}"
        f"{float(occupancy):6.2f}{float(bfactor):6.2f}"
        f"{int(frag_id):4d}{int(seg_id):4d}"
        f"  "
        f"{elem_field:>2s}"
        f"{'':2s}"
    )
    return line[:80].ljust(80)


def _format_pdb_ter_line(
    *,
    serial: int,
    res_name: str,
    chain_id: str,
    res_id,
) -> str:
    """
    Build a TER line with serial/residue/chain information.
    """
    resseq, icode = _split_resseq_icode(res_id)
    chain_char = (str(chain_id)[:1] if str(chain_id) else "A")
    res_field = str(res_name or "UNK").strip()[:3].rjust(3)
    icode_char = str(icode)[:1] if str(icode).strip() else " "
    line = (
        f"{'TER':<6}{int(serial):5d}"
        f"{'':6s}"
        f"{res_field:>3s} "
        f"{chain_char:1s}"
        f"{int(resseq):4d}"
        f"{icode_char:1s}"
    )
    return line[:80].ljust(80)


def _append_embuild_mmcif_extensions(output_path: str, rows: list, score_records: list = None):
    with open(output_path, "a") as f:
        if len(rows) > 0:
            f.write("#\n")
            f.write("loop_\n")
            f.write("_embuild_atom.id\n")
            f.write("_embuild_atom.chain_id\n")
            f.write("_embuild_atom.frag_id\n")
            f.write("_embuild_atom.segment_id\n")
            f.write("_embuild_atom.residue_score\n")
            for i, row in enumerate(rows, start=1):
                f.write(
                    f"{i} {row['chain_id']} {int(row.get('frag_id', 1))} {int(row.get('seg_id', 1))} {float(row.get('res_score', 0.0)):.4f}\n"
                )
        if score_records:
            f.write("#\n")
            f.write("loop_\n")
            f.write("_embuild_score.kind\n")
            f.write("_embuild_score.id\n")
            f.write("_embuild_score.value\n")
            for kind, sid, sval in score_records:
                f.write(f"{kind} {sid} {float(sval):.6f}\n")
        f.write("#\n")


def write_fitted_structure_cif(
    file_name_input: str,
    chains: list,
    output_path: str,
    origin: np.ndarray = None,
):
    _ = file_name_input
    if origin is None:
        origin = np.zeros((3,), dtype=np.float32)
    else:
        origin = np.asarray(origin, dtype=np.float32).reshape(3)

    rows = []
    out_chain_idx = 0
    for c in chains:
        if not getattr(c, "is_assigned", False) or c.solution is None:
            continue

        n_segments = int(c.n_segments)
        if c.solution.shape[0] >= 6:
            sol = c.solution[:6, :n_segments]
        else:
            sol = c.solution[:, :6].T

        coords = np.asarray(c.all_atom_coords, dtype=np.float32)
        seg_nums = np.asarray(c.all_atom_segment_numbers, dtype=np.int32).reshape(-1)
        frag_nums = np.asarray(getattr(c, "all_atom_frag_numbers", np.ones((coords.shape[1],), dtype=np.int32)), dtype=np.int32)
        coords_fit = rotate_chain_segmentwise(
            coords=coords,
            segment_numbers=seg_nums,
            solution=sol,
            centroid=np.asarray(c.centroid, dtype=np.float32),
        )

        coords_to_write = [coords_fit]
        if getattr(c, "use_sym", False) and getattr(c, "n_syms", 0) > 1 and getattr(c, "sym_mats", None) is not None:
            coords_sym = rotate_chain_segmentwise_sym(
                coords=coords,
                segment_numbers=seg_nums,
                solution=sol,
                centroid=np.asarray(c.centroid, dtype=np.float32),
                sym_mats=np.asarray(c.sym_mats, dtype=np.float32),
                n_syms=int(c.n_syms),
                origin=origin,
            )
            n_atoms = coords.shape[1]
            coords_to_write = [coords_sym[:, k * n_atoms:(k + 1) * n_atoms] for k in range(int(c.n_syms))]

        for xyz in coords_to_write:
            chain_char = _CHAIN_LETTERS[out_chain_idx % len(_CHAIN_LETTERS)]
            out_chain_idx += 1
            for i, rec in enumerate(c.all_atom_records):
                rows.append(
                    {
                        "chain_id": chain_char,
                        "res_id": rec["res_id"],
                        "res_name": rec["res_name"],
                        "atom_name": rec["atom_name"],
                        "element": (rec["element"][:2].strip() or rec["atom_name"][0]).strip()[:2],
                        "x": float(xyz[0, i]),
                        "y": float(xyz[1, i]),
                        "z": float(xyz[2, i]),
                        "occupancy": 1.0,
                        "bfactor": float(seg_nums[i]),  # domain id carrier
                        "frag_id": int(frag_nums[i]),
                        "seg_id": int(seg_nums[i]),
                        "res_score": 0.0,
                    }
                )

    st = _build_bp_structure_from_rows(rows)
    io = MMCIFIO()
    io.set_structure(st)
    io.save(output_path)
    _append_embuild_mmcif_extensions(output_path, rows, score_records=None)


def write_fitted_structure(
    file_name_input: str,
    chains: list,
    output_path: str,
    origin: np.ndarray = None,
    output_format: str = "auto",
):
    fmt = str(output_format).lower()
    if fmt == "auto":
        lower = output_path.lower()
        if lower.endswith(".cif") or lower.endswith(".mmcif"):
            fmt = "cif"
        else:
            fmt = "pdb"

    if fmt == "pdb":
        write_fitted_structure_pdb(file_name_input=file_name_input, chains=chains, output_path=output_path, origin=origin)
        return
    if fmt == "cif":
        write_fitted_structure_cif(file_name_input=file_name_input, chains=chains, output_path=output_path, origin=origin)
        return
    raise ValueError(f"# [StructureIO] Unsupported output format: {output_format}")


def rearrange_pdb_by_sequence(input_path: str, output_path: str) -> str:
    """
    Rearrange PDB atoms by chain/residue order to keep sequence monotonic.
    Domain-id columns and atom formatting are preserved by reusing original lines.
    """

    def _parse_int(txt: str, default: int = 0) -> int:
        s = (txt or "").strip()
        if not s:
            return int(default)
        try:
            return int(s)
        except Exception:
            buf = "".join(ch for ch in s if ch in "-0123456789")
            if not buf:
                return int(default)
            try:
                return int(buf)
            except Exception:
                return int(default)

    with open(input_path, "r") as f:
        lines = f.readlines()

    atoms = []
    remark_links = []
    chain_order = {}

    for line_idx, line in enumerate(lines):
        if line.startswith(("ATOM  ", "HETATM")):
            chain_id = line[21:22] if len(line) > 21 else "A"
            if chain_id not in chain_order:
                chain_order[chain_id] = len(chain_order)
            resseq = _parse_int(line[22:26], default=0)
            icode = line[26:27] if len(line) > 26 else " "
            serial = _parse_int(line[6:11], default=line_idx + 1)
            res_name = line[17:20].strip() if len(line) > 20 else "UNK"
            atoms.append((chain_order[chain_id], chain_id, resseq, icode, serial, line_idx, res_name, line))
        elif line.startswith("REMARK LINK"):
            remark_links.append(line)

    if len(atoms) == 0:
        if os.path.abspath(input_path) != os.path.abspath(output_path):
            shutil.copy2(input_path, output_path)
        return output_path

    atoms.sort(
        key=lambda x: (
            int(x[0]),
            int(x[2]),
            0 if str(x[3]).strip() == "" else 1,
            str(x[3]),
            int(x[4]),
            int(x[5]),
        )
    )

    with open(output_path, "w") as f:
        prev_chain = None
        ter_serial = 1
        last_res_name = "UNK"
        last_res_id = 0
        for _cidx, chain_id, resseq, icode, _serial, _line_idx, res_name, line in atoms:
            if prev_chain is not None and chain_id != prev_chain:
                f.write(
                    _format_pdb_ter_line(
                        serial=ter_serial,
                        res_name=last_res_name,
                        chain_id=prev_chain,
                        res_id=f"{int(last_res_id)}{str(last_icode).strip()}",
                    )
                    + "\n"
                )
                ter_serial += 1
            prev_chain = chain_id
            last_res_name = str(res_name or "UNK")
            last_res_id = int(resseq)
            last_icode = str(icode or " ")
            f.write(line.rstrip("\n") + "\n")
            ter_serial = max(ter_serial, _parse_int(line[6:11], default=ter_serial) + 1)
        if prev_chain is not None:
            f.write(
                _format_pdb_ter_line(
                    serial=ter_serial,
                    res_name=last_res_name,
                    chain_id=prev_chain,
                    res_id=f"{int(last_res_id)}{str(last_icode).strip()}",
                )
                + "\n"
            )
        for line in remark_links:
            f.write(line.rstrip("\n") + "\n")
        f.write("END\n")

    return output_path


def _aggregate_score_stats(chains: list):
    chain_scores = []
    segment_scores = []
    frag_scores = []
    residue_scores = []
    residue_maps = []
    frag_maps = []
    segment_maps = []

    for c in chains:
        if getattr(c, "scores", None) is None or int(c.n_atoms) == 0:
            chain_scores.append(0.0)
            segment_scores.append({})
            frag_scores.append({})
            residue_scores.append({})
            residue_maps.append({})
            frag_maps.append({})
            segment_maps.append({})
            continue

        s = np.asarray(c.scores, dtype=np.float32).reshape(-1)
        chain_score = float(np.mean(s)) if s.size > 0 else 0.0
        chain_scores.append(chain_score)

        seg_map = {}
        res_map = {}
        frag_map = {}
        residue_to_frag = {}
        frag_to_seg = {}

        seg = np.asarray(c.segment_numbers, dtype=np.int32).reshape(-1)
        res = np.asarray(c.residue_numbers, dtype=np.int32).reshape(-1)
        if getattr(c, "frag_numbers", None) is None or len(c.frag_numbers) != len(res):
            frag = _build_frag_numbers(seg)
        else:
            frag = np.asarray(c.frag_numbers, dtype=np.int32).reshape(-1)

        for i in range(len(s)):
            seg_id = int(seg[i])
            res_id = int(res[i])
            frag_id = int(frag[i])

            seg_map.setdefault(seg_id, []).append(float(s[i]))
            res_map.setdefault(res_id, []).append(float(s[i]))
            frag_map.setdefault(frag_id, []).append(float(s[i]))
            residue_to_frag.setdefault(res_id, frag_id)
            frag_to_seg.setdefault(frag_id, seg_id)

        seg_mean = {k: float(np.mean(v)) for k, v in seg_map.items()}
        frag_mean = {k: float(np.mean(v)) for k, v in frag_map.items()}
        res_mean = {k: float(np.mean(v)) for k, v in res_map.items()}

        # Fortran-like blended scores
        seg_x = {k: 0.7 * seg_mean[k] + 0.3 * chain_score for k in seg_mean.keys()}
        frag_x = {
            k: 0.7 * frag_mean[k] + 0.3 * seg_mean.get(frag_to_seg.get(k, 1), chain_score)
            for k in frag_mean.keys()
        }
        res_x = {
            k: 0.7 * res_mean[k] + 0.3 * frag_mean.get(residue_to_frag.get(k, 1), res_mean[k])
            for k in res_mean.keys()
        }

        segment_scores.append(seg_x)
        frag_scores.append(frag_x)
        residue_scores.append(res_x)
        residue_maps.append(residue_to_frag)
        frag_maps.append(frag_to_seg)
        segment_maps.append(seg_mean)

    return chain_scores, segment_scores, frag_scores, residue_scores, residue_maps


def _build_scored_rows_and_records(chains: list):
    chain_scores, segment_scores, frag_scores, residue_scores, _residue_maps = _aggregate_score_stats(chains)

    rows = []
    score_records = []
    seg_offset = 0
    frag_offset = 0
    for ci, c in enumerate(chains, start=1):
        chain_char = _CHAIN_LETTERS[(ci - 1) % len(_CHAIN_LETTERS)]
        score_records.append(("chain", chain_char, chain_scores[ci - 1]))
        for seg_id in sorted(segment_scores[ci - 1].keys()):
            score_records.append(("domain", str(seg_id + seg_offset), segment_scores[ci - 1][seg_id]))
        for frag_id in sorted(frag_scores[ci - 1].keys()):
            score_records.append(("frag", str(frag_id + frag_offset), frag_scores[ci - 1][frag_id]))

        coords = np.asarray(c.all_atom_coords, dtype=np.float32)
        seg_nums = np.asarray(c.all_atom_segment_numbers, dtype=np.int32).reshape(-1)
        res_nums = np.asarray(c.all_atom_residue_numbers, dtype=np.int32).reshape(-1)
        frag_nums = np.asarray(c.all_atom_frag_numbers, dtype=np.int32).reshape(-1)
        residue_score_map = residue_scores[ci - 1]
        for i, rec in enumerate(c.all_atom_records):
            bfac = float(residue_score_map.get(int(res_nums[i]), 0.0))
            rows.append(
                {
                    "chain_id": chain_char,
                    "res_id": rec["res_id"],
                    "res_name": rec["res_name"],
                    "atom_name": rec["atom_name"],
                    "element": (rec["element"][:2].strip() or rec["atom_name"][0]).strip()[:2],
                    "x": float(coords[0, i]),
                    "y": float(coords[1, i]),
                    "z": float(coords[2, i]),
                    "occupancy": 1.0,
                    "bfactor": bfac,
                    "frag_id": int(frag_nums[i]) + int(frag_offset),
                    "seg_id": int(seg_nums[i]) + int(seg_offset),
                    "res_score": bfac,
                }
            )
        seg_offset += int(c.n_segments)
        frag_offset += max(int(getattr(c, "n_frags", 0)), 0)
    return rows, score_records


def write_scored_structure_pdb(
    file_name_input: str,
    chains: list,
    output_path: str,
):
    """
    Fortran mapping:
    - pdbio.f90 :: score_pdb
    """
    rows, score_records = _build_scored_rows_and_records(chains)

    serial = 1
    prev_chain = None
    last_res_name = "UNK"
    last_res_id = 1
    with open(output_path, "w") as f:
        # REMARK summary (PDB only)
        for kind, sid, sval in score_records:
            if kind == "chain":
                f.write(f"REMARK chain score   {sid} {float(sval):8.3f}\n")
            elif kind == "domain":
                f.write(f"REMARK domain score {int(sid):4d} {float(sval):8.3f}\n")
            elif kind == "frag":
                f.write(f"REMARK frag score   {int(sid):4d} {float(sval):8.3f}\n")

        for row in rows:
            if prev_chain is not None and row["chain_id"] != prev_chain:
                f.write(
                    _format_pdb_ter_line(
                        serial=serial,
                        res_name=last_res_name,
                        chain_id=prev_chain,
                        res_id=last_res_id,
                    )
                    + "\n"
                )
                serial += 1
            prev_chain = row["chain_id"]
            last_res_name = str(row.get("res_name", "UNK"))
            last_res_id = row.get("res_id", serial)

            element = str(row.get("element", "")).strip()
            if len(element) == 0:
                atom_txt = str(row.get("atom_name", "")).strip()
                element = (atom_txt[:1] if len(atom_txt) > 0 else "X")
            line = _format_pdb_atom_line(
                serial=serial,
                atom_name=row.get("atom_name", "X"),
                res_name=row.get("res_name", "UNK"),
                chain_id=row.get("chain_id", "A"),
                res_id=row.get("res_id", serial),
                x=float(row.get("x", 0.0)),
                y=float(row.get("y", 0.0)),
                z=float(row.get("z", 0.0)),
                occupancy=float(row.get("occupancy", 1.0)),
                bfactor=float(row.get("bfactor", 0.0)),
                frag_id=int(row.get("frag_id", 1)),
                seg_id=int(row.get("seg_id", 1)),
                element=element,
                record="ATOM",
            )
            f.write(line + "\n")
            serial += 1
        if len(rows) > 0:
            f.write(
                _format_pdb_ter_line(
                    serial=serial,
                    res_name=last_res_name,
                    chain_id=prev_chain,
                    res_id=last_res_id,
                )
                + "\n"
            )
            serial += 1
        f.write("END\n")


def write_scored_structure_cif(
    file_name_input: str,
    chains: list,
    output_path: str,
):
    _ = file_name_input
    rows, score_records = _build_scored_rows_and_records(chains)
    st = _build_bp_structure_from_rows(rows)
    io = MMCIFIO()
    io.set_structure(st)
    io.save(output_path)
    _append_embuild_mmcif_extensions(output_path, rows, score_records=score_records)


def write_scored_structure(
    file_name_input: str,
    chains: list,
    output_path: str,
    output_format: str = "auto",
):
    fmt = str(output_format).lower()
    if fmt == "auto":
        lower = output_path.lower()
        if lower.endswith(".cif") or lower.endswith(".mmcif"):
            fmt = "cif"
        else:
            fmt = "pdb"

    if fmt == "pdb":
        write_scored_structure_pdb(file_name_input=file_name_input, chains=chains, output_path=output_path)
        return
    if fmt == "cif":
        write_scored_structure_cif(file_name_input=file_name_input, chains=chains, output_path=output_path)
        return
    raise ValueError(f"# [StructureIO] Unsupported output format: {output_format}")


def parse_chaindata(filename):
    # Backward-compatible facade retained for older helper scripts.
    chains, _restraints = read_structure(filename)
    n_chains = len(chains)
    chain_names = [getattr(c, "raw_chain_id", str(i + 1)) for i, c in enumerate(chains)]
    print(f"# [StructureIO] parsed {n_chains} chains: {','.join(chain_names)}")
    return chains, n_chains


def summarize_chain_domain_semantics(chains: list, max_pairs: int = 8) -> list[dict]:
    out = []
    for c in chains:
        pairs = list(getattr(c, "remark_link_pairs", []) or [])
        shown = pairs[: max(int(max_pairs), 0)]
        pair_txt = ",".join(f"{int(a)}-{int(b)}" for a, b in shown) if len(shown) > 0 else "-"
        if len(pairs) > len(shown):
            pair_txt = f"{pair_txt},...(+{len(pairs) - len(shown)})"
        out.append(
            {
                "chain_index": int(getattr(c, "chain_id", 0)),
                "raw_chain_id": str(getattr(c, "raw_chain_id", "") or ""),
                "residues": int(getattr(c, "n_residues", 0)),
                "domains": int(getattr(c, "n_segments", 0)),
                "adj_source": str(getattr(c, "adj_source", "unknown")),
                "remark_links": int(getattr(c, "n_remark_link_pairs", 0)),
                "adj_edges": int(getattr(c, "n_adj_edges", 0)),
                "adjacency_pairs": pair_txt,
            }
        )
    return out
