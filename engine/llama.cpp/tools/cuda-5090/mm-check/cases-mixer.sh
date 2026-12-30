#!/usr/bin/env bash
# tokens, SMs, residual in place, up matrix is a weight, seed. Or tokens, heads, seed for the gates
printf '%s\n' "256 170 1 1 1" "257 170 1 1 2" "300 170 0 1 3" "33 170 1 0 4" "7 170 0 1 5" "271 64 1 1 6" "520 170 1 1 7" "1 8 1 1 8" "257 32 9" "300 8 10" "256 82 1 1 11" "520 82 1 1 12" "300 48 1 1 13" "520 128 0 1 14" "271 84 1 1 15" | xargs -P 8 -L 1 timeout 200 "$1"
