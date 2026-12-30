#!/usr/bin/env bash
# keys, words, streams, own weights, seed
printf '%s\n' "512 64 1 0 1" "1280 67 1 0 2" "769 64 2 1 3" "6144 64 1 0 4" "1000 100 1 1 5" "513 71 1 0 6" | xargs -P 6 -L 1 timeout 60 "$1"
