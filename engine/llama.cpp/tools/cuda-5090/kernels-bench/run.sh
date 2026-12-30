#!/usr/bin/env bash
# The three kernel gains of 0.2 against release 0.1 on one RTX 5090: every bit and the time. Needs no model. About 3 minutes, stops by itself after
# BUDGET seconds. Results in $OUT/v02-kernels.txt
#   OUT=<folder> ./run.sh
# lib01 is the library of 0.1 (0c1c43ce1), lib the new one. The baseline "0.1" runs before, between and after the others, its spread is the noise.
# "off" is the new library with the three switches off: it has to be 0.1.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:-$HERE/out}; mkdir -p "$OUT"; cd "$HERE" || exit 1
BUDGET=${BUDGET:-225}; RES=$OUT/v02-kernels.txt; : > "$RES"; say() { echo "$*" | tee -a "$RES"; }
[ -d lib ] || { zstd -dcf --long=30 v02-kernels-*.tar.zst | tar -x || exit 1; }
smi() { nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null; }
say "# $(date -u +%FT%TZ) $(head -1 BUILD)"; say "# $(smi)"
OFF=ICEPICK_OFF=mid-rows,q8-flow,experts-flow MID=ICEPICK_OFF=q8-flow,experts-flow Q8=ICEPICK_OFF=mid-rows,experts-flow EXP=ICEPICK_OFF=mid-rows,q8-flow
part() { # <title> <bench arguments> -- <label|folder|environment>...
    local title=$1 args=$2 raw left l d e; shift 3; raw=$OUT/raw-${title//[ ,]/-}.txt; : > "$raw"
    for r in "$@"; do
        IFS='|' read -r l d e <<< "$r"; left=$((BUDGET - SECONDS)); [ "$left" -gt 6 ] || { say "# NO TIME for $title, $l"; continue; }
        # shellcheck disable=SC2086
        (cd "$d" && env LD_LIBRARY_PATH=. $e timeout -k 2 "$((left < 30 ? left : 30))" ./mm-bench --label "$l" --samples 5 --ms "${MS:-15}" $args 2> "$OUT/err-$l.txt") | grep us/job >> "$raw" || say "FAILED $title, $l: $(tail -n 1 "$OUT/err-$l.txt")"
        grep -hoE "prompt blocks use the (q8-flow|experts-flow) kernel" "$OUT/err-$l.txt" | sort -u | sed "s/^/# $l: /" >> "$OUT/used.txt"
    done
    say "== $title"; python3 table.py "$raw" | tee -a "$RES"
}
: > "$OUT/used.txt"
# the bits first: joined jobs against single ones, 1 to 1,024 rows. The new way and the way of 0.1 side by side, no times here
(cd lib && LD_LIBRARY_PATH=. timeout -k 2 100 ./test-job-fusion > "$OUT/fusion-new.txt" 2>&1; echo $? > "$OUT/fusion-new.rc") &
(cd lib && env $OFF LD_LIBRARY_PATH=. timeout -k 2 100 ./test-job-fusion > "$OUT/fusion-old.txt" 2>&1; echo $? > "$OUT/fusion-old.rc") & wait
for w in old new; do say "joined jobs, $w way, $(grep -q 'Device 0' "$OUT/fusion-$w.txt" && echo on the card || echo ON THE CPU, WORTH NOTHING): $(grep 'graphs with the same bits' "$OUT/fusion-$w.txt" | tail -1) (exit code $(cat "$OUT/fusion-$w.rc"))"; grep "^FAIL" "$OUT/fusion-$w.txt" | head -10 | tee -a "$RES"; done; say "# $SECONDS s"
B="|lib01|X="
# "back": the look back in processes of its own. It has no 8 bit product, and "near" lives in the L2 cache: its time depends on where its memory is
part "65 rows"   "--cols 65 --skip back"   -- "0.1$B" "mid-rows|lib|$MID" "0.1-b$B" "all|lib|X=" "0.1-c$B"
part "1024 rows" "--cols 1024 --skip back" -- "0.1$B" "q8-flow|lib|$Q8" "experts-flow|lib|$EXP" "0.1-b$B" "all|lib|X=" "off|lib|$OFF" "0.1-c$B"
part "1024 rows, look back" "--cols 1024 --only back" -- "off|lib|$OFF" "0.1$B" "q8-flow|lib|$Q8" "all|lib|X=" "0.1-b$B"
# the same look back with other memory held in front of it: how much the place alone moves 0.1, and whether the switches do anything at the same place.
# "after q8": behind the 8 bit products in one process, as in the first kit
raw=$OUT/raw-place.txt; : > "$raw"
for h in 0 2 6 12 20 32 48 80 "after q8"; do
    a="--only near --hold $h"; [ "$h" != "after q8" ] || a="--only q8_0,near"
    for r in "0.1$B" "off|lib|$OFF" "all|lib|X="; do
        IFS='|' read -r l d e <<< "$r"; [ $((BUDGET - SECONDS)) -gt 6 ] || { say "# NO TIME for $h, $l"; continue; }
        # shellcheck disable=SC2086
        (cd "$d" && env LD_LIBRARY_PATH=. $e timeout -k 2 20 ./mm-bench --label "$l" --samples 5 --ms 15 $a 2> /dev/null) | grep "look back near" | sed "s/look back near /near, $h /" >> "$raw"
    done
done
say "== look back near, MB held in front of it"; python3 table.py --place "$raw" | tee -a "$RES"
# the borders. 24, 129, 200 and 255 rows: the new library must take the old way
for n in 24 25 37 128 129 200 255 256; do part "$n rows, mixer" "--cols $n --only mixer" -- "0.1$B" "all|lib|X=" "0.1-b$B"; done
for n in 25 26 28 30 32 33 37 40 41 48 49 64 96 128; do part "$n rows, products" "--cols $n --only q8_0" -- "0.1$B" "mid-rows|lib|$MID" "0.1-b$B"; done
sort -u "$OUT/used.txt" | tee -a "$RES"
say "# $(smi)"; say "# $SECONDS s"
say "VERDICT bits: $(grep -c '^BITS: the same' "$RES") tables with the same bits as 0.1, $(grep -c '^BITS: [0-9]' "$RES") with others. Time: $(grep -c '^SLOWER' "$RES") cases more than 1 % slower than 0.1 and outside the noise"
