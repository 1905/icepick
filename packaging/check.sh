#!/usr/bin/env bash
# Binary hygiene check: packaging/check.sh <binary> <expected marker string>.
# Ensures no test fakes, demo mode, update-server test overrides, or local build paths leak into release binaries.
set -euo pipefail
export LC_ALL=C
[[ -s $1 ]] || { echo "FAILED: there is no program $1" >&2; exit 1; }
# Only status 1 means a successful scan with no matches.
scan() {
  local status
  grep -aoE -- "$1" "$2" || {
    status=$?
    if (( status != 1 )); then
      echo "FAILED: grep could not scan $2 (status $status)" >&2
      return "$status"
    fi
  }
}
bad=0
while IFS=$'	' read -r what pattern; do
  hits=$(scan "$pattern" "$1" | sort -u | sed -n 1,3p)
  if [[ -n $hits ]]; then echo "FAILED: $what: $hits" >&2; bad=1; fi
done <<'LIST'
QA driver	--qa-driver|icepick_qa_driver
stand-ins of the tests	icepick_fakes|key-of-(lium|vast|runpod)|sk-(fake|demo)-icepick
the demo	There is no state
another server or another key for updates	ICEPICK_UPDATE_TEST[A-Z_]*
stand-ins for providers and machines	ICEPICK_TRY[A-Z_]*
paths of the build machine	/[[:alnum:]_.-]+/(\.cargo|\.rustup|macos-xbuild|rust-builder)/[A-Za-z0-9._/-]*
LIST
usual="Set Icepick as default in OpenCode" dev="Set Icepick Dev as default in OpenCode"
[[ ${ICEPICK_EDITION:-} == dev ]] && own=$dev other="$usual|Icepick update list" || own=$usual other="Icepick Dev"
hits=$(scan "$other" "$1" | sort -u)
if [[ -n $hits ]] || ! grep -aF -- "$own" "$1" >/dev/null; then echo "FAILED: this is a program of the other Icepick. It says ${hits:-not "$own"}" >&2; bad=1; fi
grep -aF -- "$2" "$1" >/dev/null || { echo "FAILED: this is not Icepick, or it cannot be read" >&2; bad=1; }
(( bad == 0 )) && echo "ok: $(basename "$1"), no stand-ins, no demo, no paths of this machine"
exit $bad
