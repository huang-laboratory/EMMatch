import mrcfile
import numpy as np


def parse_mrc(mrc_path, ignore_nxyzstart=False, apix=None, origin_shift=None, verbose=False):
    from emalign.tools.interp3d import Interp3D
    interp3d = Interp3D()

    with mrcfile.open(mrc_path, mode='r', permissive=True) as mrc:
        map = np.asarray(mrc.data.copy(), dtype=np.float32)
        voxel_size = np.asarray([mrc.voxel_size.x, mrc.voxel_size.y, mrc.voxel_size.z], dtype=np.float32)
        nxyzstart = np.asarray([mrc.header.nxstart, mrc.header.nystart, mrc.header.nzstart], dtype=np.float32)
        origin = np.asarray([mrc.header.origin.x, mrc.header.origin.y, mrc.header.origin.z], dtype=np.float32)
        nxyz = (mrc.header.nx, mrc.header.ny, mrc.header.nz)
        angle = np.asarray([mrc.header.cellb.alpha, mrc.header.cellb.beta, mrc.header.cellb.gamma], dtype=np.float32)

        ### check orthogonal
        try:
            assert(angle[0] == angle[1] == angle[2] == 90.0)
        except AssertionError:
            print("# Error, input grid is not orthogonal.")
            exit()

        ### reorder axes
        mapcrs = np.subtract([mrc.header.mapc, mrc.header.mapr, mrc.header.maps], 1)
        sort = np.asarray([0, 1, 2], dtype=np.int64)
        for i in range(3):
            sort[mapcrs[i]] = i
        nxyzstart = np.asarray([nxyzstart[i] for i in sort])
        nxyz = np.asarray([nxyz[i] for i in sort])
        nxyz_old = nxyz

    map = np.transpose(map, axes=2-sort[::-1])

    ### shift origin according to n*start
    if not ignore_nxyzstart:
        origin += np.multiply(nxyzstart, voxel_size)

    ### interpolate grid interval
    if apix is not None:
        try:
            assert(voxel_size[0] == voxel_size[1] == voxel_size[2] == apix and origin_shift is None)
        except AssertionError:
            target_voxel_size = np.asarray([apix, apix, apix], dtype=np.float32)
            if verbose:
                print("# [MrcIo] Rescale voxel size from {} to {}".format(voxel_size, target_voxel_size))
            if origin_shift is not None:
                shiftx, shifty, shiftz = origin_shift[0], origin_shift[1], origin_shift[2]
                origin += origin_shift
            else:
                shiftx = shifty = shiftz = 0.0

            interp3d.del_mapout()
            interp3d.cubic(
                map,
                voxel_size[2],
                voxel_size[1],
                voxel_size[0],
                apix,
                shiftz,
                shifty,
                shiftx,
                nxyz[2],
                nxyz[1],
                nxyz[0],
            )
            map = interp3d.mapout
            nxyz = np.asarray([interp3d.pextx, interp3d.pexty, interp3d.pextz], dtype=np.int64)
            voxel_size = target_voxel_size

    assert(np.all(nxyz == np.asarray([map.shape[2], map.shape[1], map.shape[0]], dtype=np.int64)))

    return map, origin, nxyz, voxel_size, nxyz_old


def parse_and_shift_mrc(mrc_path, ignore_nxyzstart=False, apix=None, verbose=False):
    map, origin, nxyz, voxel_size, nxyz_old = parse_mrc(
        mrc_path,
        ignore_nxyzstart=ignore_nxyzstart,
        apix=apix,
        verbose=verbose,
    )
    if apix is None:
        apix = voxel_size[0]
    try:
        assert np.all(np.abs(np.round(origin / voxel_size) - origin / voxel_size) < 1e-6)
    except AssertionError:
        origin_shift = voxel_size * (np.round(origin / voxel_size) - origin / voxel_size)
        map, origin, nxyz, voxel_size, nxyz_old = parse_mrc(
            mrc_path,
            ignore_nxyzstart=ignore_nxyzstart,
            apix=apix,
            origin_shift=origin_shift,
            verbose=verbose,
        )
    assert np.all(np.abs(np.round(origin / voxel_size) - origin / voxel_size) < 1e-6)
    nxyzstart = np.round(origin / voxel_size).astype(np.int64)
    return map, voxel_size, nxyzstart


def write_mrc(file_name, map, voxel_size, origin=(0.0, 0.0, 0.0), nxyzstart=(0, 0, 0)):
    mrc = mrcfile.new(file_name, overwrite=True)
    mrc.set_data(map)
    (mrc.header.nxstart, mrc.header.nystart, mrc.header.nzstart) = nxyzstart
    (mrc.header.origin.x, mrc.header.origin.y, mrc.header.origin.z) = origin
    mrc.voxel_size = [voxel_size[i] for i in range(3)]
    mrc.close()


if __name__ == "__main__":
    import time
    import argparse
    from numba import cuda

    parser = argparse.ArgumentParser(description="Parse and shift MRC file.")
    parser.add_argument("-i", "--input", type=str, required=True, help="Input MRC file.")
    parser.add_argument("-o", "--output", type=str, required=True, help="Output MRC file.")
    parser.add_argument("-a", "--apix", type=float, default=None, help="Target voxel size.")
    parser.add_argument("--ignore_nxyzstart", action="store_true", help="Ignore nxyzstart.")
    args = parser.parse_args()

    use_cuda = bool(cuda.is_available())
    
    start_time = time.time()
    map, voxel_size, nxyzstart = parse_and_shift_mrc(args.input, ignore_nxyzstart=args.ignore_nxyzstart, apix=args.apix)

    write_mrc(args.output, map, voxel_size, nxyzstart=nxyzstart)
    end_time = time.time()
    print(f"# Time cost: {end_time - start_time}")
