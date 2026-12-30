#!/usr/bin/env bash
# Every gain of branch n-read2 switched off alone, on one RTX 5090, about 60 seconds. Writes each.txt.
#
#   ./each.sh            all of them
#   ./each.sh q8-line    only this one, 10 seconds
#
# "with" is the column where the gain is on. +5 % in "without" means that the gain makes this case 5 % faster. "layer" holds every
# product behind the job that it has in front in the model: a gain that is good alone and bad there is not a gain.
set -uo pipefail
cd "$(dirname "$0")"
export LD_LIBRARY_PATH=.
declare -A CASES=(
    [prompt-mixer]="mixer" [hc-inplace]="mixer" [prompt-down]="mixer" [norm-by-token]="mixer" [mixer-prefetch]="mixer"
    [prompt-norm-gate]="out" [prompt-gated]="out" [q8-line]="q8_0" [q8-parts]="q8_0" [expert-prefetch]="K " [look-balance]="look back"
    [top-k-one]="choice" [lists-and-mask]="choice")
NAMES=(prompt-mixer hc-inplace prompt-down norm-by-token mixer-prefetch prompt-norm-gate prompt-gated q8-line q8-parts expert-prefetch look-balance top-k-one lists-and-mask)
[ $# -eq 0 ] || NAMES=("$@")
run() { env ${1:+${ON:-ICEPICK_OFF}=$1} timeout 30 ./mm-bench --label "$2" --only "$3" --samples 5 --ms 20 2>err.txt || { echo "# FAILED $2 $3: $(tail -n 1 err.txt)"; }; }
{
    for only in layer mixer out q8_0 "K " "look back" choice; do run "" with "$only"; done
    for n in "${NAMES[@]}"; do run "$n" "$n" "${CASES[$n]}"; run "$n" "$n" layer; done
    for only in layer mixer; do run "" with-2 "$only"; done
    # off in the engine: here it is on, so a minus means that it is good
    [ $# -gt 0 ] || for only in layer "K "; do ON=ICEPICK_ON run stream-weights stream-weights "$only"; done
    grep -h "largest window" err.txt | sort -u | sed 's/^/# FYI /'
} | grep -v "^# [^F]" > each-raw.txt
awk '/^# FYI/ { print; next }
     /^# FAILED/ { print; bad = 1; next }
     { run = $1; h = $NF; l = $0; sub(/^[^ ]+ +/, "", l); name = substr(l, 1, index(l, " cols ") - 1); sub(/ +$/, "", name); match($0, /us\/job +[0-9.]+/); us = substr($0, RSTART + 6, RLENGTH - 6) + 0
       if (!(name in hash)) hash[name] = h; else if (hash[name] != h) { print "# DIFFERENT RESULT BITS: " run " " name; bad = 1 }
       if (run == "with") base[name] = us; else printf "%-18s %-20s with %8.2f us  without %8.2f us  %+6.1f %%\n", run, name, base[name], us, 100*(us/base[name] - 1) }
     END { print bad ? "# BITS: DIFFERENT OR A RUN FAILED" : "# BITS: the same in all runs" }' each-raw.txt | sed -e 's/^with-2 \(.*\)without/again  \1again  /' -e 's/^stream-weights\(.*\)with \(.*\)without/stream-weights\1off  \2on     /' | tee each.txt
echo "# $SECONDS s"
