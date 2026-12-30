#!/usr/bin/env bash
# Pack mm-bench with the libraries of a finished CUDA build. Run on the Linux build host after ../build.sh or cmake.
#
#   ./build.sh <source dir> <build dir> <package.tar.zst>
#
# The build directory must hold bin/libggml*.so* and, for the kernel check in the same package, bin/test-backend-ops, and bin/test-job-fusion.
set -euo pipefail
[ $# -eq 3 ] || { sed -n '2,6p' "$0" >&2; exit 1; }
SRC=$(cd "$1" && pwd) BUILD=$(cd "$2" && pwd) OUT=$(realpath -m "$3")
BUILDER=${BUILDER:-icepick-llama-builder:cuda12.8.1-gcc14-sm120}
HERE=$(cd "$(dirname "$0")" && pwd)
TMP=$(mktemp -d "$(dirname "$OUT")/.mm-bench.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp --tmpfs /tmp:exec --cpus 4 --cpu-shares 128 -v "$SRC:/src:ro" -v "$BUILD:/build:ro" -v "$HERE:/here:ro" -v "$TMP:/out" \
    --entrypoint nice "$BUILDER" -n 15 bash -euc '
    cd /build/bin
    for f in libggml.so.? libggml-base.so.? libggml-cuda.so libggml-cpu-*.so test-backend-ops test-job-fusion; do
        [ ! -e "$f" ] || strip --strip-unneeded -o "/out/$f" "$f"
    done
    cp -L "$(gcc -print-file-name=libgomp.so.1)" /out/libgomp.so.1
    ln -s /out/libggml.so.? /tmp/libggml.so; ln -s /out/libggml-base.so.? /tmp/libggml-base.so
    g++-14 -std=c++17 -O2 -Wall -Wextra -I/src/ggml/include /here/mm-bench.cpp -o /out/mm-bench -L/tmp -lggml -lggml-base -Wl,--allow-shlib-undefined'
cp "$HERE/run.sh" "$HERE/each.sh" "$TMP/"
[ ! -f "$HERE/../run.sh" ] || cp "$HERE/../run.sh" "$TMP/run-ops.sh"
{ echo "source: 1905/icepick (engine/llama.cpp) commit ${COMMIT:-$(git -C "$SRC" rev-parse HEAD)}"; echo "built: $(date -u +%FT%H:%MZ) with $BUILDER"; } > "$TMP/BUILD"
chmod 755 "$TMP"
tar -C "$TMP" --sort=name --owner=0 --group=0 --numeric-owner -cf - . | nice -n 15 zstd -q -10 -T4 -f -o "$OUT"
chmod 644 "$OUT"
(cd "$(dirname "$OUT")" && sha256sum "$(basename "$OUT")" | tee "$(basename "$OUT" .tar.zst).sha256")
