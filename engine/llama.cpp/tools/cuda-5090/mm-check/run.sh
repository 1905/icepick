#!/usr/bin/env bash
# run.sh <checkout> <work dir>: builds the checks in the builder image without a GPU and runs all cases side by side
set -uo pipefail
S=$(realpath "$1") W=$(realpath -m "$2"); mkdir -p "$W"; HERE=$S/tools/cuda-5090/mm-check
IMAGE=${IMAGE:-icepick-llama-builder:cuda12.8.1-gcc14-sm120}
docker run --rm --init --name "icepick-mm-check-$$" --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e "ONLY=${ONLY:-}" --cpus 8 --cpu-shares 128 -v "$S:$S:ro" -v "$W:$W" -w "$W" --entrypoint nice "$IMAGE" -n 15 \
    bash -uc '
S=$1 HERE=$1/tools/cuda-5090/mm-check
python3 "$HERE/extract.py" "$S" cuda || exit 1
cxx() { g++-14 -std=c++17 -O2 -g -fsanitize=address -ffp-contract=off -fno-strict-aliasing -w -fpermissive -Icuda -I"$HERE" -I"$S/ggml/include" -I"$S/ggml/src" -I/usr/local/cuda/include -Wl,--unresolved-symbols=ignore-all "$HERE/$1.cpp" -o "$1" 2> "$1.err" || { echo "$1 does not compile"; grep -E "error" "$1.err" | head -${ERRS:-15}; return 1; }; }
export ASAN_OPTIONS=detect_stack_use_after_return=0:detect_leaks=0
rc=0; pids=()
for c in ${ONLY:-q8 experts gdn round index mixer look down topk rows copy pick dp4a}; do [ -f "$HERE/check-$c.cpp" ] || continue; ( cxx check-$c && "$HERE/cases-$c.sh" ./check-$c ) & pids+=($!); done
for p in "${pids[@]}"; do wait $p || rc=1; done
[ $rc = 0 ] && echo "OK" || echo "FAILED"; exit $rc' bash "$S"
