#!/usr/bin/env bash
# Times the matrix kernels of the package on one RTX 5090, in less than 90 seconds. Writes results.txt.
#
#   ./run.sh                          the changes one after the other, compared with all of them off
#   ./run.sh mixer                    the kernels of the mixer (qwen4.cu) in the same way, about 45 seconds
#   ./run.sh 'name|VAR=value' ...     own runs, each with its own environment variables
set -uo pipefail
cd "$(dirname "$0")"
BUDGET=${BUDGET:-85}
OFF=ICEPICK_OFF
# all changes off, all on, each one alone, the two that are off by default, and again off and on: small jobs vary from start to start
RUNS=("before|$OFF=early-load,early-next,whole-rows,q4k-moe" "all|"
      "early-load|$OFF=early-next,whole-rows,q4k-moe" "early-next|$OFF=early-load,whole-rows,q4k-moe"
      "whole-rows|$OFF=early-load,early-next,q4k-moe" "q4k-moe|$OFF=early-load,early-next,whole-rows"
      "expert-rows|ICEPICK_ON=expert-rows" "~long-row|ICEPICK_ON=long-row"
      "before-again|$OFF=early-load,early-next,whole-rows,q4k-moe" "all-again|")
if [ "${1:-}" = mixer ]; then
    RUNS=("before|$OFF=mixer" "all|" "mixer-in|$OFF=mixer-down,mixer-up" "mixer-down|$OFF=mixer-in,mixer-up" "mixer-up|$OFF=mixer-in,mixer-down"
          "mixer-low|$OFF=mixer-tall" "mixer-split|ICEPICK_ON=mixer-split" "before-again|$OFF=mixer" "all-again|")
    ARGS=${ARGS:---only mixer --cols 1,2,3,5}
elif [ $# -gt 0 ]; then
    RUNS=("$@")
fi
export LD_LIBRARY_PATH=.
OUT=results.txt
smi() { nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader 2>/dev/null; }
{ echo "# $(date -u +%FT%TZ) $(head -n1 BUILD 2>/dev/null)"; echo "# $(smi)"; } | tee "$OUT"
status=0
for run in "${RUNS[@]}"; do
    [ -n "$run" ] || continue
    left=$((BUDGET - SECONDS))
    if [ "$left" -lt 5 ]; then echo "# TIMEOUT: no time left for ${run%%|*}" | tee -a "$OUT"; status=1; continue; fi
    # shellcheck disable=SC2086
    env ${run#*|} timeout -k 2 "$left" ./mv-bench --label "${run%%|*}" ${ARGS:-} 2>err.txt | tee -a "$OUT"
    rc=${PIPESTATUS[0]}
    grep -h "^icepick:" err.txt | sort -u | sed 's/^/# /' | tee -a "$OUT"
    [ "$rc" = 0 ] || { echo "# FAILED ${run%%|*}: exit code $rc, $(tail -n 2 err.txt | tr '\n' ' ')" | tee -a "$OUT"; status=1; }
done
# The same case must give the same bits in every run, except in runs whose name starts with "~" (they change the order of the sums).
# Then one table: time per job in us of each run, and the difference to the first run.
awk '$1 != "#" { run = $1; h = $NF; sub(/^[^ ]+ +/, ""); match($0, /us\/job +[0-9.]+/); us = substr($0, RSTART + 6, RLENGTH - 6) + 0; sub(/ +jobs.*/, "")
         if (run !~ /^~/) { if (($0 in seen) && seen[$0] != h) { print "# DIFFERENT RESULT BITS: " run " " $0; bad = 1 } seen[$0] = h }
         if (!($0 in row)) { row[$0] = 1; rows[++nr] = $0 } if (!(run in col)) { col[run] = 1; cols[++nc] = run } t[$0, run] = us }
     END { printf "%-32s", "us per job"; for (c = 1; c <= nc; ++c) printf " %16s", cols[c]; print ""
           for (r = 1; r <= nr; ++r) { printf "%-32s", rows[r]; b = t[rows[r], cols[1]]
               for (c = 1; c <= nc; ++c) { v = t[rows[r], cols[c]]; if (b > 0 && v > 0) printf " %8.3f %+6.1f%%", v, 100*(v/b - 1); else printf " %16s", v ? v : "-" } print "" }
           print bad ? "# BITS: DIFFERENT" : nr ? "# BITS: the same in all runs" : "# BITS: nothing was measured"; exit bad || !nr }' "$OUT" > table.txt || status=1
tee -a "$OUT" < table.txt
{ echo "# $(smi)"; echo "# $SECONDS s"; } | tee -a "$OUT"
exit $status
