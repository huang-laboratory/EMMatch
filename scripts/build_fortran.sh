#!/usr/bin/env bash
# Build both ifort and gfortran Fortran binaries for EMAlign my_fortran_v3.
# Run on a compute/login node with ifort + gfortran + FFTW3 available.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${ROOT}/emalign/fortran"
BIN="${ROOT}/emalign/bin"
BUILD="${SRC}/_build"

mkdir -p "${BIN}" "${BUILD}"

IFORT_BIN="/opt/intel/composer_xe_2015.1.133/bin/intel64/ifort"
GFORTRAN_BIN="/share/sw/gcc/gcc-8.2.0/bin/gfortran"
if [[ ! -x "${IFORT_BIN}" ]] && command -v ifort >/dev/null 2>&1; then
  IFORT_BIN="$(command -v ifort)"
fi
if [[ ! -x "${GFORTRAN_BIN}" ]] && command -v gfortran >/dev/null 2>&1; then
  GFORTRAN_BIN="$(command -v gfortran)"
fi

compat_patch() {
  python3 - <<'PY' "$1" "$2"
import re, sys
src, dst = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()
text = text.replace("(24x, a8, i)", "(24x, a8, i0)")
text = re.sub(r"(\w+)\s*==\s*\.true\.", r"\1 .eqv. .true.", text)
text = re.sub(r"(\w+)\s*==\s*\.false\.", r"\1 .eqv. .false.", text)
open(dst, "w", encoding="utf-8").write(text)
PY
}

write_compat_random() {
  local dir="$1"
  cat > "${dir}/compat_random.f90" <<'EOF'
subroutine seed(iseed)
implicit none
integer, intent(in) :: iseed
integer :: n, i
integer, allocatable :: seed_values(:)
call random_seed(size=n)
allocate(seed_values(n))
do i = 1, n
    seed_values(i) = iseed + 37 * (i - 1)
end do
call random_seed(put=seed_values)
deallocate(seed_values)
end subroutine seed

subroutine random(value)
implicit none
real, intent(out) :: value
call random_number(value)
end subroutine random
EOF
}

prepare_tree() {
  local build_dir="$1"
  local needs_compat="$2"
  local src_dir="${SRC}"
  if ! compgen -G "${SRC}/*.f90" > /dev/null; then
    if [[ "${needs_compat}" -eq 1 && -d "${BUILD}/src_compat" ]]; then
      src_dir="${BUILD}/src_compat"
    elif [[ -d "${BUILD}/src_ifort" ]]; then
      src_dir="${BUILD}/src_ifort"
    fi
  fi
  rm -rf "${build_dir}"
  mkdir -p "${build_dir}"
  for f in "${src_dir}"/*.f90; do
    base="$(basename "${f}")"
    if [[ "${needs_compat}" -eq 1 && "${src_dir}" == "${SRC}" ]]; then
      compat_patch "${f}" "${build_dir}/${base}"
    else
      cp "${f}" "${build_dir}/${base}"
    fi
  done
  write_compat_random "${build_dir}"
}

build_variant() {
  local tag="$1"
  local build_dir="$2"
  shift 2
  local -a fc=("$@")
  local -a link=(-lfftw3)

  cd "${build_dir}"
  echo "[build:${tag}] meanshift -> ${BIN}/emalign_meanshift_${tag}"
  "${fc[@]}" meanshift_driver.f90 "${link[@]}" -o "${BIN}/emalign_meanshift_${tag}"

  if [[ "${tag}" == "gfortran" ]]; then
    link=(-lfftw3 -lfftw3f -lm)
  fi
  echo "[build:${tag}] ftmatch -> ${BIN}/emalign_ftmatch_${tag}"
  "${fc[@]}" ftmatch_driver.f90 compat_random.f90 "${link[@]}" -o "${BIN}/emalign_ftmatch_${tag}"
}

if [[ ! -x "${IFORT_BIN}" ]]; then
  echo "[build] ERROR: ifort not found (${IFORT_BIN})" >&2
  exit 1
fi
if [[ ! -x "${GFORTRAN_BIN}" ]]; then
  echo "[build] ERROR: gfortran not found (${GFORTRAN_BIN})" >&2
  exit 1
fi

BUILD_IFORT="${BUILD}/src_ifort"
BUILD_GFORTRAN="${BUILD}/src_compat"
prepare_tree "${BUILD_IFORT}" 0
prepare_tree "${BUILD_GFORTRAN}" 1

build_variant ifort "${BUILD_IFORT}" \
  "${IFORT_BIN}" -openmp -I/usr/include -L/usr/lib/x86_64-linux-gnu

GFORTRAN_FLAGS=(-O3 -fopenmp -I/usr/include -ffree-line-length-none -std=legacy)
if "${GFORTRAN_BIN}" -fdec-format-defaults -E -x f95 /dev/null >/dev/null 2>&1; then
  GFORTRAN_FLAGS+=(-fdec-format-defaults)
fi
build_variant gfortran "${BUILD_GFORTRAN}" \
  "${GFORTRAN_BIN}" "${GFORTRAN_FLAGS[@]}"

echo "[build] done"
ls -la "${BIN}"/emalign_meanshift_* "${BIN}"/emalign_ftmatch_*
