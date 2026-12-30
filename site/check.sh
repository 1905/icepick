#!/usr/bin/env bash
# The tests of the website, without the internet and without a browser: Python 3.11 and Node 22. The others are in README.md.
set -euo pipefail
cd "$(dirname "$0")"
python3 -B -W error -m unittest tests/build_test.py
