#!/bin/bash
# Build FFTW in single and double precision for the CPU backend, into .deps/fftw
# inside the repository. Nothing is installed system-wide.
#
# Usage: scripts/install_fftw.sh [parallel jobs, default 2]
set -euo pipefail

version=3.3.10
sha256=56c932549852cddcfafdab3820b0200c7742675be92179e59e6215b340e26467
jobs=${1:-2}

repository=$(cd "$(dirname "$0")/.." && pwd)
prefix=$repository/.deps/fftw
work=$repository/.deps/build/fftw
tarball=fftw-$version.tar.gz

if [ -f "$prefix/lib/libfftw3.so" ] && [ -f "$prefix/lib/libfftw3f.so" ]; then
    echo "FFTW already installed in $prefix"
    exit 0
fi

mkdir -p "$work"
cd "$work"
if [ ! -f "$tarball" ]; then
    curl --fail --location --silent --show-error -o "$tarball" "https://www.fftw.org/$tarball"
fi
echo "$sha256  $tarball" | sha256sum --check --quiet

# FFTW builds one precision per configure, so build twice from clean trees.
for precision in double float; do
    rm -rf "$precision"
    mkdir "$precision"
    tar -xzf "$tarball" -C "$precision" --strip-components=1
    flags="--prefix=$prefix --enable-shared --disable-static --enable-openmp"
    if [ "$(uname -m)" = x86_64 ]; then
        flags="$flags --enable-avx2"
    fi
    if [ "$precision" = float ]; then
        flags="$flags --enable-float"
    fi
    (cd "$precision" && ./configure $flags >configure.log && make -j"$jobs" >make.log && make install >install.log)
    echo "built FFTW ($precision)"
done
echo "FFTW installed in $prefix"
