#!/usr/bin/env bash
# Compares the joined small jobs (qwen4-tail.cu) with the jobs that ran before them, on the GPU. Writes diag.txt.
#
#   ./diag.sh                    the patterns router and ffn_tail
#   ./diag.sh memory_in index    these patterns
#
# "whole against single" compares with single nodes. The engine never ran those where llama.cpp joins jobs itself (choice of
# the experts, weighted sum), so a difference there is no fault. The lines behind "=== new joins against old jobs" count: the
# same graphs with all joins and with the joins of qwen4-tail.cu switched off, as the engine ran before.
set -uo pipefail
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ALL=${ALL:-memory-in,ffn-tail,router-top8,index-select,look-in,look-norm}
[ $# -gt 0 ] || set -- router ffn_tail
exec > >(tee diag.txt) 2>&1
status=0
for p in "$@"; do
    echo "=== $p: with all joins"
    ./test-job-fusion --diagnose "new-$p.bin" "$p" 2>/dev/null | cut -c1-420 || status=1
    echo "=== $p: with the joins off ($ALL)"
    ICEPICK_OFF=$ALL ./test-job-fusion --diagnose "old-$p.bin" "$p" 2>/dev/null | cut -c1-420 || status=1
done
echo "=== new joins against old jobs"
for p in "$@"; do
    echo "$p: $(./test-job-fusion --compare "new-$p.bin" "old-$p.bin" | cut -c1-420)"
    [ "${PIPESTATUS[0]}" = 0 ] || status=1
done
exit $status
