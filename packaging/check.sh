#!/usr/bin/env bash
# Binary hygiene check: packaging/check.sh <binary> <expected marker string>.
# Ensures no test fakes, demo mode, update-server test overrides, or local build paths leak into release binaries.
set -euo pipefail
[[ -s $1 ]] || { echo "FAILED: there is no program $1" >&2; exit 1; }
bad=0
while IFS=$'	' read -r what pattern; do
  hits=$(grep -aoE "$pattern" "$1" | sort -u | sed -n 1,3p) || true
  if [[ -n $hits ]]; then echo "FAILED: $what: $hits" >&2; bad=1; fi
done <<'LIST'
stand-ins of the tests	icepick_fakes|key-of-(lium|vast|runpod)|sk-(fake|demo)-icepick
the demo	There is no state
another server or another key for updates	ICEPICK_UPDATE_TEST[A-Z_]*
stand-ins for providers and machines	ICEPICK_TRY[A-Z_]*
paths of the build machine	/root/(\.cargo|\.rustup|macos-xbuild|rust-builder)/[A-Za-z0-9._/-]*
LIST
usual="Set Icepick as default in OpenCode" dev="Set Icepick Dev as default in OpenCode"
[[ ${ICEPICK_EDITION:-} == dev ]] && own=$dev other="$usual|Icepick update list" || own=$usual other="Icepick Dev"
hits=$(grep -aoE "$other" "$1" | sort -u) || true
if [[ -n $hits ]] || ! grep -aqF "$own" "$1"; then echo "FAILED: this is a program of the other Icepick. It says ${hits:-not "$own"}" >&2; bad=1; fi
grep -aqF "$2" "$1" || { echo "FAILED: this is not Icepick, or it cannot be read" >&2; bad=1; }
(( bad == 0 )) && echo "ok: $(basename "$1"), no stand-ins, no demo, no paths of this machine"
exit $bad
