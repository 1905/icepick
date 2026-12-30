#!/usr/bin/env bash
# heads of v, heads of q and k, tokens, seed, state in place (2: the inputs only)
printf '%s\n' "4 2 256 1 0" "4 2 257 2 1" "2 1 1024 3 1" "4 2 300 4 1" "2 1 271 5 0" "2 1 272 6 1" "32 16 256 7 1" "4 2 1000 8 1" "32 16 300 9 2" "4 2 1024 10 2" | xargs -P 8 -L 1 timeout 300 "$1"  # the largest one takes 60 s alone
