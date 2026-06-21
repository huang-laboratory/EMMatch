from __future__ import annotations

import shlex
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from emalign.pipeline.transforms import RigidTransform


_DEF_FMT = {".pdb": "pdb", ".cif": "cif", ".mmcif": "cif"}
PDB_MAX_ATOM_SERIAL = 99999
PDB_MAX_RESSEQ = 9999


def _to_cif_path(path: str) -> str:
    p = Path(path)
    if p.suffix.lower() in {".cif", ".mmcif"}:
        return str(p)
    return str(p.with_suffix(".cif"))


def _requires_cif(structure: Any) -> bool:
    atom_count = 0
    for atom in structure.get_atoms():
        atom_count += 1
        if atom_count > PDB_MAX_ATOM_SERIAL:
            return True
    for chain in structure.get_chains():
        cid = str(chain.id)
        if len(cid) != 1:
            return True
    for residue in structure.get_residues():
        rid = residue.get_id()
        if len(rid) >= 2:
            try:
                resseq = int(rid[1])
            except Exception:
                return True
            if resseq > PDB_MAX_RESSEQ:
                return True
    return False


def detect_structure_format(path: str) -> str:
    lower = str(path).lower()
    if lower.endswith(".cif") or lower.endswith(".mmcif"):
        return "cif"
    if lower.endswith(".pdb"):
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


def _tokenize_cif_row(line: str) -> list[str]:
    lexer = shlex.shlex(line, posix=False)
    lexer.whitespace_split = True
    lexer.commenters = ""
    return list(lexer)


def _tokenize_cif_row_fast(line: str, expected_fields: int) -> tuple[list[str], bool]:
    toks = line.split()
    if len(toks) == expected_fields:
        return toks, False
    return _tokenize_cif_row(line), True


def _is_atom_site_data_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.startswith("#"):
        return False
    if stripped.startswith("loop_"):
        return False
    if stripped.startswith("data_"):
        return False
    if stripped.startswith("_"):
        return False
    return True


def _write_cif_from_template(
    input_path: str,
    output_path: str,
    transform: RigidTransform,
    profile: bool = False,
    profile_tag: str = "",
) -> str:
    t0 = perf_counter()
    lines = Path(input_path).read_text(encoding="utf-8").splitlines()
    t_read = perf_counter() - t0

    loop_start = None
    col_start = None
    data_start = None
    data_end = None
    columns: list[str] = []

    t1 = perf_counter()
    i = 0
    while i < len(lines):
        if lines[i].strip() != "loop_":
            i += 1
            continue

        j = i + 1
        cols: list[str] = []
        while j < len(lines) and lines[j].strip().startswith("_atom_site."):
            cols.append(lines[j].strip())
            j += 1

        if not cols:
            i += 1
            continue

        k = j
        while k < len(lines) and _is_atom_site_data_line(lines[k]):
            k += 1

        loop_start = i
        col_start = i + 1
        data_start = j
        data_end = k
        columns = cols
        break

    t_scan = perf_counter() - t1
    if loop_start is None or col_start is None or data_start is None or data_end is None or not columns:
        raise ValueError(f"Could not locate _atom_site loop in CIF template: {input_path}")

    required = {"_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z"}
    if not required.issubset(set(columns)):
        missing = ", ".join(sorted(required.difference(set(columns))))
        raise ValueError(f"CIF template missing required coordinate columns: {missing}")

    ix = columns.index("_atom_site.Cartn_x")
    iy = columns.index("_atom_site.Cartn_y")
    iz = columns.index("_atom_site.Cartn_z")

    t2 = perf_counter()
    n_rows = int(data_end - data_start)
    updated_rows: list[str] = [""] * n_rows
    rows_tokens: list[list[str]] = []
    rows_tokens_extend = rows_tokens.append
    coords_arr = np.empty((n_rows, 3), dtype=np.float64)
    fallback_tokenize_count = 0
    for ridx, line in enumerate(lines[data_start:data_end]):
        toks, used_fallback = _tokenize_cif_row_fast(line, len(columns))
        if used_fallback:
            fallback_tokenize_count += 1
        if len(toks) != len(columns):
            raise ValueError(
                f"Unsupported CIF atom_site row width in template: got {len(toks)} fields, expected {len(columns)}"
            )
        rows_tokens_extend(toks)
        coords_arr[ridx, 0] = float(toks[ix])
        coords_arr[ridx, 1] = float(toks[iy])
        coords_arr[ridx, 2] = float(toks[iz])

    if n_rows <= 0:
        raise ValueError(f"No atom rows found in CIF template: {input_path}")
    t_tokenize = perf_counter() - t2

    t3 = perf_counter()
    moved = transform.apply(coords_arr)
    for ridx, (toks, xyz) in enumerate(zip(rows_tokens, moved, strict=True)):
        toks[ix] = f"{float(xyz[0]):.3f}"
        toks[iy] = f"{float(xyz[1]):.3f}"
        toks[iz] = f"{float(xyz[2]):.3f}"
        updated_rows[ridx] = " ".join(toks)
    t_transform = perf_counter() - t3

    t4 = perf_counter()
    out = str(Path(output_path).resolve())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        for line in lines[:data_start]:
            handle.write(line + "\n")
        for line in updated_rows:
            handle.write(line + "\n")
        for line in lines[data_end:]:
            handle.write(line + "\n")
    t_write = perf_counter() - t4
    if profile:
        print(
            "# [StructureIO] "
            f"tag={profile_tag or '-'} "
            "mode=cif_template "
            f"rows={n_rows} "
            f"read={t_read:.6f}s "
            f"scan={t_scan:.6f}s "
            f"tokenize={t_tokenize:.6f}s "
            f"tokenize_fallback={fallback_tokenize_count} "
            f"transform={t_transform:.6f}s "
            f"write={t_write:.6f}s "
            f"total={perf_counter() - t0:.6f}s"
        )
    return out


def apply_transform_to_structure(
    input_path: str,
    output_path: str,
    transform: RigidTransform,
    output_format: str = "pdb",
    profile: bool = False,
    profile_tag: str = "",
) -> str:
    t_total = perf_counter()
    in_fmt = detect_structure_format(input_path)

    out = str(Path(output_path).resolve())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fmt = str(output_format).lower()
    if fmt == "auto":
        fmt = detect_structure_format(out)

    # Fast path for common EMAlign case: CIF -> CIF.
    # Avoid Biopython parsing + per-atom transform because template rewrite already applies the transform.
    if fmt == "cif" and in_fmt == "cif":
        t_write = perf_counter()
        out_final = _write_cif_from_template(
            input_path,
            out,
            transform,
            profile=profile,
            profile_tag=profile_tag,
        )
        dt_write = perf_counter() - t_write
        if profile:
            print(
                "# [StructureIO] "
                f"tag={profile_tag or '-'} "
                f"in_fmt={in_fmt} req_fmt={fmt} out={out_final} "
                "mode=cif_template_fastpath atoms=- "
                "parse=0.000000s apply=0.000000s "
                f"write={dt_write:.6f}s "
                f"total={perf_counter() - t_total:.6f}s"
            )
        return out_final

    try:
        from Bio.PDB import MMCIFIO, MMCIFParser, PDBIO, PDBParser
        from Bio.PDB.PDBExceptions import PDBIOException
    except Exception as exc:
        raise ImportError("biopython is required for structure transform IO") from exc

    if in_fmt == "pdb":
        parser = PDBParser(QUIET=True)
    else:
        parser = MMCIFParser(QUIET=True)

    t_parse = perf_counter()
    structure = parser.get_structure("structure", input_path)
    dt_parse = perf_counter() - t_parse

    t_apply = perf_counter()
    atom_count = 0
    for atom in structure.get_atoms():
        x = transform.apply(atom.coord.reshape(1, 3))[0]
        atom.coord = x
        atom_count += 1
    dt_apply = perf_counter() - t_apply

    write_mode = "-"
    dt_write = 0.0
    out_final = out
    if fmt == "pdb":
        if _requires_cif(structure):
            t_write = perf_counter()
            out_cif = _to_cif_path(out)
            io = MMCIFIO()
            io.set_structure(structure)
            io.save(out_cif)
            dt_write = perf_counter() - t_write
            out_final = out_cif
            write_mode = "mmcifio_from_structure"
            if profile:
                print(
                    "# [StructureIO] "
                    f"tag={profile_tag or '-'} "
                    f"in_fmt={in_fmt} req_fmt={fmt} out={out_final} "
                    f"mode={write_mode} atoms={atom_count} "
                    f"parse={dt_parse:.6f}s apply={dt_apply:.6f}s write={dt_write:.6f}s "
                    f"total={perf_counter() - t_total:.6f}s"
                )
            return out_final
        io = PDBIO()
        io.set_structure(structure)
        try:
            t_write = perf_counter()
            io.save(out)
            dt_write = perf_counter() - t_write
            out_final = out
            write_mode = "pdbio"
            if profile:
                print(
                    "# [StructureIO] "
                    f"tag={profile_tag or '-'} "
                    f"in_fmt={in_fmt} req_fmt={fmt} out={out_final} "
                    f"mode={write_mode} atoms={atom_count} "
                    f"parse={dt_parse:.6f}s apply={dt_apply:.6f}s write={dt_write:.6f}s "
                    f"total={perf_counter() - t_total:.6f}s"
                )
            return out_final
        except PDBIOException:
            out_cif = _to_cif_path(out)
            if in_fmt == "cif":
                t_write = perf_counter()
                out_final = _write_cif_from_template(
                    input_path,
                    out_cif,
                    transform,
                    profile=profile,
                    profile_tag=profile_tag,
                )
                dt_write = perf_counter() - t_write
                write_mode = "cif_template_fallback"
                if profile:
                    print(
                        "# [StructureIO] "
                        f"tag={profile_tag or '-'} "
                        f"in_fmt={in_fmt} req_fmt={fmt} out={out_final} "
                        f"mode={write_mode} atoms={atom_count} "
                        f"parse={dt_parse:.6f}s apply={dt_apply:.6f}s write={dt_write:.6f}s "
                        f"total={perf_counter() - t_total:.6f}s"
                    )
                return out_final
            t_write = perf_counter()
            io = MMCIFIO()
            io.set_structure(structure)
            io.save(out_cif)
            dt_write = perf_counter() - t_write
            out_final = out_cif
            write_mode = "mmcifio_fallback"
            if profile:
                print(
                    "# [StructureIO] "
                    f"tag={profile_tag or '-'} "
                    f"in_fmt={in_fmt} req_fmt={fmt} out={out_final} "
                    f"mode={write_mode} atoms={atom_count} "
                    f"parse={dt_parse:.6f}s apply={dt_apply:.6f}s write={dt_write:.6f}s "
                    f"total={perf_counter() - t_total:.6f}s"
                )
            return out_final
    if fmt == "cif":
        t_write = perf_counter()
        io = MMCIFIO()
        io.set_structure(structure)
        io.save(out)
        dt_write = perf_counter() - t_write
        out_final = out
        write_mode = "mmcifio"
        if profile:
            print(
                "# [StructureIO] "
                f"tag={profile_tag or '-'} "
                f"in_fmt={in_fmt} req_fmt={fmt} out={out_final} "
                f"mode={write_mode} atoms={atom_count} "
                f"parse={dt_parse:.6f}s apply={dt_apply:.6f}s write={dt_write:.6f}s "
                f"total={perf_counter() - t_total:.6f}s"
            )
        return out_final
    raise ValueError(f"Unsupported output format: {output_format}")
