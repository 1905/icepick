#!/usr/bin/env bash
# groups, old words, places in a list, picks of a word, CUDA blocks, SMs, most pieces of a worker, seed
printf '%s\n' "3 4096 1024 26 8 4 3 1" "3 2048 1024 32 7 3 9 2" "2 8192 1536 40 9 5 2 3" "3 512 512 64 12 6 2 4" "4 1024 512 6 11 5 2 5" "2 256 256 60 4 2 3 6" "6 1024 512 20 10 5 4 7" "5 2048 1024 16 23 12 2 8" | xargs -P 8 -L 1 timeout 100 "$1"
