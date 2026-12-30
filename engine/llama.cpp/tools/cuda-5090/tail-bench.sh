#!/usr/bin/env bash
# Times the joined small jobs of qwen4exp (qwen4-tail.cu) against the single jobs on one RTX 5090, in less than 90 seconds.
# Needs test-job-fusion and the ggml libraries in this folder. Writes tail-bench.txt.
#
#   ./tail-bench.sh             all of them, for 1 to 5 rows
#   ./tail-bench.sh memory_in   only this pattern
#
# Each line is one pattern of a layer, with the jobs around it that make its inputs and copy its outputs. So the difference
# between two columns is what a layer gains or loses, the time itself says little. The weights are in the L2 cache here,
# in the model they come from video memory. The last line says whether all runs gave the same bits. Exit code 0: they did.
set -uo pipefail
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
BUDGET=${BUDGET:-85}
NAMES=${NAMES:-"memory-in ffn-tail router-top8 index-select look-in look-norm"}
PATTERNS=${1:-"memory_in router ffn_tail index look"}
OUT=tail-bench.txt
ALL=${NAMES// /,}
{ echo "# $(date -u +%FT%TZ) $(head -n1 BUILD 2>/dev/null)"; echo "# $(nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.mem --format=csv,noheader 2>/dev/null)"; } | tee "$OUT"
status=0
run() { # run <label> <names for ICEPICK_OFF>
    for p in $PATTERNS; do
        local left=$((BUDGET - SECONDS))
        [ "$left" -ge 4 ] || { echo "# TIMEOUT: no time left for $1 $p" | tee -a "$OUT"; status=1; continue; }
        ICEPICK_OFF=$2 timeout -k 2 "$left" ./test-job-fusion --time "$p" 2>err.txt | grep -E "^(time|FAIL)" | sed "s/^time/$1/" >>"$OUT"
        local rc=${PIPESTATUS[0]}
        [ "$rc" = 0 ] || { echo "# FAILED $1 $p: exit code $rc, $(tail -n 2 err.txt | tr '\n' ' ')" | tee -a "$OUT"; status=1; }
    done
    grep -h "icepick: .* joined" err.txt | sed "s/^/# $1: /" | sort -u >>"$OUT"
}
run before "$ALL"
run joined ""
run early-off router-early
run before-again "$ALL"
run joined-again ""
awk '$1 !~ /^#/ && $3 == "rows" { k = $2 " " $4; if (!(k in row)) { row[k] = 1; rows[++n] = k } if (!($1 in col)) { col[$1] = 1; cols[++m] = $1 }
         t[k, $1] = $6; if ((k in hash) && hash[k] != $NF) { print "# DIFFERENT BITS: " $1 " " k; bad = 1 } hash[k] = $NF; seen[k]++ }
     END { printf "%-22s", "us per graph, rows"; for (c = 1; c <= m; ++c) printf " %18s", cols[c]; print ""
           for (r = 1; r <= n; ++r) { printf "%-22s", rows[r]; b = t[rows[r], cols[1]]
               for (c = 1; c <= m; ++c) { v = t[rows[r], cols[c]]; if (v != "") printf " %9.2f %+8.2f", v, v - b; else printf " %18s", "-" } print "" ; if (seen[rows[r]] < m) few = 1 }
           if (!n) print "# NOTHING MEASURED"; else if (bad) print "# BITS: DIFFERENT"; else if (few) print "# BITS: the same, but not every run has every line"; else print "# BITS: the same in all runs"
           exit bad || few || !n }' "$OUT" >table.txt || status=1
tee -a "$OUT" <table.txt
echo "# $SECONDS s" | tee -a "$OUT"
exit $status
