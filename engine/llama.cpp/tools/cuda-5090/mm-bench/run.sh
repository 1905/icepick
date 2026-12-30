#!/usr/bin/env bash
# Times the prompt kernels of the package on one RTX 5090, old and new, in less than 90 seconds. Writes results.txt.
#
#   ./run.sh                          all changes off, all on, both again, then the tiles of the Q8_0 kernel one by one
#   ./run.sh 'name|VAR=value' ...     own runs, each with its own environment variables
#   ARGS="--cols 300" ./run.sh        another number of tokens
set -uo pipefail
cd "$(dirname "$0")"
BUDGET=${BUDGET:-85}
OFF=ICEPICK_OFF=q8-ring,expert-pairs,gdn-chunks,round-fast,index-wide,prompt-mixer,hc-inplace,prompt-norm-gate,prompt-gated,prompt-down,look-balance,q8-line,q8-parts,top-k-one,lists-and-mask,expert-prefetch,mixer-prefetch,norm-by-token
RUNS=("before|$OFF" "after|X=" "before-2|$OFF" "after-2|X="
      "tile-128|ICEPICK_Q8_TILE=128 ARGS2=q8_0" "tile-64|ICEPICK_Q8_TILE=64 ARGS2=q8_0" "tile-32|ICEPICK_Q8_TILE=32 ARGS2=q8_0")
[ $# -eq 0 ] || RUNS=("$@")
export LD_LIBRARY_PATH=.
OUT=results.txt
smi() { nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null; }
{ echo "# $(date -u +%FT%TZ) $(head -n1 BUILD 2>/dev/null)"; echo "# $(smi)"; } | tee "$OUT"
status=0
for run in "${RUNS[@]}"; do
    left=$((BUDGET - SECONDS))
    if [ "$left" -lt 5 ]; then echo "# TIMEOUT: no time left for ${run%%|*}" | tee -a "$OUT"; status=1; continue; fi
    only=(); case $run in *ARGS2=*) only=(--only "${run##*ARGS2=}");; esac
    # shellcheck disable=SC2086
    env ${run#*|} timeout -k 2 "$left" ./mm-bench --label "${run%%|*}" "${only[@]}" ${ARGS:-} 2>err.txt | tee -a "$OUT"
    rc=${PIPESTATUS[0]}
    grep -h "prompt blocks use" err.txt | sort -u | sed 's/^/# /' | tee -a "$OUT"
    [ "$rc" = 0 ] || { echo "# FAILED ${run%%|*}: exit code $rc, $(tail -n 2 err.txt | tr '\n' ' ')" | tee -a "$OUT"; status=1; }
done
# The same case must give the same bits in every run. Then one table: time per job in us, the difference to the first run, and
# the sum over a prompt block of 1,024 tokens for the runs that hold all cases.
awk '$1 != "#" { run = $1; h = $NF; name = substr($0, 14, 20); sub(/ +$/, "", name); match($0, /us\/job +[0-9.]+/); us = substr($0, RSTART + 6, RLENGTH - 6) + 0
         match($0, /ms\/block +[0-9.]+/); ms = substr($0, RSTART + 8, RLENGTH - 8) + 0
         if ((name in seen) && seen[name] != h) { print "# DIFFERENT RESULT BITS: " run " " name; bad = 1 } seen[name] = h
         if (!(name in row)) { row[name] = 1; rows[++nr] = name } if (!(run in col)) { col[run] = 1; cols[++nc] = run } t[name, run] = us; sum[run] += ms; cnt[run]++ }
     END { printf "%-18s", "us per job"; for (c = 1; c <= nc; ++c) printf " %16s", cols[c]; print ""
           for (r = 1; r <= nr; ++r) { printf "%-18s", rows[r]; b = t[rows[r], cols[1]]
               for (c = 1; c <= nc; ++c) { v = t[rows[r], cols[c]]; if (b > 0 && v > 0) printf " %8.2f %+6.1f%%", v, 100*(v/b - 1); else printf " %16s", v ? v : "-" } print "" }
           printf "%-18s", "ms per block"; for (c = 1; c <= nc; ++c) if (cnt[cols[c]] == nr) printf " %8.2f        ", sum[cols[c]]; else printf " %16s", "-"; print ""
           print bad ? "# BITS: DIFFERENT" : "# BITS: the same in all runs"; exit bad || !nr }' "$OUT" > table.txt || status=1
tee -a "$OUT" < table.txt
{ echo "# $(smi)"; echo "# $SECONDS s"; } | tee -a "$OUT"
exit $status
