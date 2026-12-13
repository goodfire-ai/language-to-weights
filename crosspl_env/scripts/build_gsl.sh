#!/usr/bin/env bash
# Build GNU Scientific Library 2.8 into <package root>/gsl (the tasks' C dependency). ~2-5 min with
# gcc + make. Needs curl or a local tarball.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PREFIX=${CROSSPL_GSL_PREFIX:-$ROOT/gsl}
BUILD=$ROOT/build_gsl
TARBALL=${GSL_TARBALL:-$BUILD/gsl-2.8.tar.gz}
if [ -f "$PREFIX/lib/libgsl.so" ] && [ -f "$PREFIX/lib/libgslcblas.so" ]; then
  echo "[gsl] present at $PREFIX"
  exit 0
fi
mkdir -p "$BUILD"
cd "$BUILD"
[ -f "$TARBALL" ] || curl -fsSL -o "$TARBALL" https://ftp.gnu.org/gnu/gsl/gsl-2.8.tar.gz
echo "6a99eeed15632c6354895b1dd542ed5a855c0f15d9ad1326c6fe2b2c9e423190  $TARBALL" | sha256sum -c -
tar xzf "$TARBALL"
cd gsl-2.8
./configure --prefix="$PREFIX" --quiet >configure.log 2>&1
make -j"$(nproc)" >make.log 2>&1
make install >install.log 2>&1
ls "$PREFIX/lib/libgsl.so" "$PREFIX/lib/libgslcblas.so" >/dev/null &&
  echo "[gsl] installed at $PREFIX"
