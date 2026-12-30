#!/usr/bin/env bash
printf "%s\n" 0 1 2 3 | xargs -P 4 -L 1 timeout 100 "$1"
