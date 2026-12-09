import os
import argparse
import numpy as np

from emmatch.io.mrc_io import parse_and_shift_mrc
from emmatch.io.structure_io import write_points_as_pdb
from emmatch.utils.misc_utils import abspath
from emmatch.utils.class_utils import MRC, Points
from emmatch.utils.runtime_config import configure_wsl_cuda_driver
from emmatch.tools.mean_shift import mean_shift
from emmatch.tools.mean_shift_merge import mean_shift_merge
from emmatch.utils.misc_utils import get_timestamp


def _write_empty_points(path: str) -> None:
    write_points_as_pdb(path, np.zeros((0, 3), dtype=np.float32), bfactor=np.zeros((0,), dtype=np.float32))


def main(args):
    _, time0 = get_timestamp()
    configure_wsl_cuda_driver()
    if not bool(getattr(args, "use_cpu", False)):
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(getattr(args, "gpu", "0"))

    num_threads = int(getattr(args, "num_threads", getattr(args, "nt", 4)))
    try:
        import numba
        numba.set_num_threads(num_threads)
    except Exception:
        pass
    out_dir = abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    from emmatch.utils.resolution import normalize_resolution

    effective, _skip, note = normalize_resolution(args.resolution, side="prob_map")
    args.resolution = effective
    if note:
        print(note)
    assert float(args.threshold) >= 0.0, f"Threshold must be non-negative, but got {args.threshold}"
    assert int(num_threads) > 0, f"Number of threads must be positive, but got {num_threads}"

    output_path = os.path.join(out_dir, "mc.pdb")
    print(f"# [MeanShift] Input map path: {abspath(args.prob_map)}")
    print(f"# [MeanShift] Output MCP path: {abspath(output_path)}")

    temp_data = parse_and_shift_mrc(args.prob_map, ignore_nxyzstart=False, apix=args.apix)
    map_data = MRC()
    map_data.data = temp_data[0].transpose(2, 1, 0)  # (Z,Y,X) -> (X,Y,Z)
    map_data.vsize = temp_data[1]
    map_data.nxyzstart = temp_data[2]
    map_data.origin = np.asarray(map_data.nxyzstart, dtype=np.float64) * np.asarray(map_data.vsize, dtype=np.float64)

    point_data = Points()

    threshold = float(args.threshold)
    print(f"# [MeanShift] threshold: {threshold}")
    from emmatch.tools.meanshift_fortran_parity import map2gp_fortran_order

    _gp, _origrid, threshold_voxels = map2gp_fortran_order(map_data.data, threshold)

    shifted_points = 0
    ms_backend = "empty"
    print(f"# [MeanShift] ms_mode={args.ms_mode}")
    if threshold_voxels > 0:
        mean_shift(
            map_data,
            point_data,
            threshold_voxels,
            args.resolution,
            max_shift=args.max_shift,
            threshold=threshold,
            use_gpu=(not bool(getattr(args, "use_cpu", False))),
            max_iter=int(args.max_iter),
            ms_mode=args.ms_mode,
            gp=_gp,
            origrid=_origrid,
        )
        shifted_points = int(len(getattr(point_data, "cd", [])))
        ms_backend = str(getattr(point_data, "backend", "cpu_numba"))

    print(f"# [MeanShift] backend={ms_backend} threshold_voxels={threshold_voxels} shifted={shifted_points}")

    if shifted_points <= 0:
        _write_empty_points(output_path)
        _, time1 = get_timestamp()
        print(f"# [MeanShift] Mean shift time consumption {time1 - time0:.6f} s (empty MCP)")
        return {
            "backend": ms_backend,
            "threshold": float(args.threshold),
            "threshold_voxels": int(threshold_voxels),
            "shifted_points": 0,
            "merge_input_points": 0,
            "merged_points": 0,
            "output_path": abspath(output_path),
        }

    merge_input_points = int(len(getattr(point_data, "cd", [])))
    print(f"# [MeanShift] Points before merge: {merge_input_points}")
    shifted_grid_for_class = None
    if getattr(args, "class_map", None):
        gp_shifted = np.asarray(point_data.cd, dtype=np.float64) + 1.0
        shifted_grid_for_class = np.rint(gp_shifted).astype(np.int32) - 1
    mean_shift_merge(
        map_data,
        point_data,
        float(args.density_cut),
        float(args.merge_cut),
        merge_backend=str(getattr(args, "merge_backend", "ckdtree")),
    )
    merge_output_points = int(len(getattr(point_data, "coords", [])))
    print(f"# [MeanShift] Points after merge: {merge_output_points}")

    if merge_output_points <= 0:
        _write_empty_points(output_path)
    else:
        densities = np.asarray(point_data.densities, dtype=np.float64)
        if getattr(args, "class_map", None) and shifted_grid_for_class is not None:
            from emmatch.pipeline.map_ldps import apply_fortran_class_sign_flip_from_origrid

            densities = apply_fortran_class_sign_flip_from_origrid(
                origrid=shifted_grid_for_class,
                member=np.asarray(point_data.member, dtype=np.int32),
                merged_densities=densities,
                class_map_path=str(args.class_map),
                resample_apix=float(args.apix),
            )
            print("# [MeanShift] class_sign_flip=fortran_grid_vote")
        write_points_as_pdb(output_path, point_data.coords, bfactor=densities)
        ldps_txt = os.path.join(out_dir, "ldps.txt")
        with open(ldps_txt, "w", encoding="utf-8") as handle:
            for row in zip(point_data.coords, densities):
                x, y, z = row[0]
                d = float(row[1])
                handle.write(f"{x:20.8f}{y:20.8f}{z:20.8f}{d:20.8f}\n")
    _, time1 = get_timestamp()
    print(f"# [MeanShift] Mean shift time consumption {time1 - time0:.6f} s")

    return {
        "backend": ms_backend,
        "threshold": float(args.threshold),
        "threshold_voxels": int(threshold_voxels),
        "shifted_points": int(shifted_points),
        "merge_input_points": int(merge_input_points),
        "merged_points": int(merge_output_points),
        "output_path": abspath(output_path),
    }


def get_args(parser):
    parser.add_argument("--prob_map", "-i", type=str, required=True, help="Input probability map file; required")
    parser.add_argument("--out_dir", "-o", type=str, required=True, help="Output directory of processed models; required")

    parser.add_argument("--threshold", "-t", type=float, default=3.0, help="Threshold for probability map; default=3.0")
    parser.add_argument("--resolution", "-r", type=float, default=6.0, help="Resolution of probability map; default=6.0")
    parser.add_argument("--max_shift", "-ms", type=float, default=12.0, help="Max radius to shift; default=12.0")
    parser.add_argument("--merge_cut", "-mc", type=float, default=0.5, help="Max distance to merge points; default=0.5")
    parser.add_argument("--density_cut", "-dc", type=float, default=0.01, help="Minimum normalized relative density kept after merge; default=0.01")
    parser.add_argument("--apix", "-a", type=float, default=1.0, help="apix of probability map; default=1.0")
    parser.add_argument("--class_map", "-c", type=str, default=None, help="Optional class map (0/1/2). Fortran grid-level sign flip after merge.")
    parser.add_argument("--max_iter", type=int, default=10000, help="Maximum mean-shift iterations per seed; default=10000")

    parser.add_argument(
        "--ms_mode",
        type=str.lower,
        choices=["numba", "numba_cuda"],
        default="numba_cuda",
        help="Mean-shift mode; choices: numba|numba_cuda; default=numba_cuda",
    )
    parser.add_argument("--num_threads", "-nt", dest="num_threads", type=int, default=4, help="Number of threads; default=4")
    parser.add_argument("--gpu", "-bg", type=str, default="0", help="CUDA device id used by numba/cupy paths; default: 0")
    parser.add_argument("--use_cpu", action="store_true", default=False, help="Force CPU mean-shift path even when CUDA is available.")
    parser.add_argument(
        "--merge_backend",
        type=str.lower,
        choices=["ckdtree", "fortran"],
        default="ckdtree",
        help="Merge backend: ckdtree (scipy ball query, default) or fortran (O(n^2) numba reference)",
    )

    return parser


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    args = get_args(parser).parse_args()
    main(args)
