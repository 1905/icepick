#!/usr/bin/env bash
# pack.sh <source> <build with test-job-fusion> <commit> <cuda-5090 package of 0.1> <package.tar.zst>: on the build host, packs the kit of run.sh
set -euo pipefail
[ $# -eq 5 ] || { sed -n 2p "$0" >&2; exit 1; }
SRC=$(realpath "$1") BUILD=$(realpath "$2") OLD=$(realpath "$4") OUT=$(realpath -m "$5")
T=$(mktemp -d "$(dirname "$OUT")/.v02-kernels.XXXXXX"); trap 'rm -rf "$T"' EXIT; mkdir "$T/lib" "$T/lib01"
zstd -dc "$OLD" | tar -x -C "$T/lib01" --wildcards './lib*' ./BUILD; V01=$(sed -n 's/^source: .*commit //p' "$T/lib01/BUILD"); rm "$T/lib01/BUILD"
[ "$V01" = 0c1c43ce12f446a551d987c7e73d0285ec91b00b ] || { echo "$OLD is not release 0.1" >&2; exit 1; }
docker run --rm -e HOME=/tmp --tmpfs /tmp:exec --cpus 3 --cpu-shares 128 -v "$SRC:/src:ro" -v "$BUILD:/build:ro" -v "$T:/out" --entrypoint nice icepick-llama-builder:cuda12.8.1-gcc14-sm120 -n 15 bash -euc '
    cd /build/bin
    for f in libggml.so.? libggml-base.so.? libggml-cuda.so libggml-cpu-*.so test-job-fusion; do strip --strip-unneeded -o "/out/lib/$f" "$f"; done
    cp -L "$(gcc-14 -print-file-name=libgomp.so.1)" /out/lib/libgomp.so.1
    ln -s /out/lib/libggml.so.? /tmp/libggml.so; ln -s /out/lib/libggml-base.so.? /tmp/libggml-base.so
    g++-14 -std=c++17 -O2 -I/src/ggml/include /src/tools/cuda-5090/mm-bench/mm-bench.cpp -o /out/lib/mm-bench -L/tmp -lggml -lggml-base -Wl,--allow-shlib-undefined
    cp /out/lib/mm-bench /out/lib01/'
cp "$SRC"/tools/cuda-5090/kernels-bench/{run.sh,table.py} "$T/"
echo "source: 1905/icepick (engine/llama.cpp) branch v02-kernels commit $3 against 0.1 ($V01), CUDA 12.8.1, built $(date -u +%FT%H:%MZ)" > "$T/BUILD"
chmod -R a+rX "$T"; tar -C "$T" --sort=name --owner=0 --group=0 --numeric-owner -cf - . | nice -n 15 zstd -q -9 -T3 --long=30 -f -o "$OUT"; chmod 644 "$OUT"
(cd "$(dirname "$OUT")" && sha256sum "$(basename "$OUT")" | tee "$(basename "$OUT" .tar.zst).sha256"); ls -la "$OUT"
