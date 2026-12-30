#!/usr/bin/env bash
# columns, rows, k, kind of values (0: random, 1: many zeros, 2: small whole numbers, 3: two thirds -inf), seed. Or rows, rows in a group, picks, k, extra cells, padding, seed for the lists
printf '%s\n' "6144 6 320 0 1" "6144 6 320 1 2" "6144 6 320 2 3" "6144 6 320 3 4" "513 40 320 1 5" "700 20 700 2 6" "1025 20 1 2 7" "16384 3 320 3 8" "3000 10 2999 3 9" "321 30 320 0 10" "24 8 6144 320 3 1000 11" "13 8 700 32 4 8 12" "20 4 513 100 5 0 13" "9 8 2048 320 128 4 14" | xargs -P 8 -L 1 timeout 60 "$1"
