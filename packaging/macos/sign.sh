#!/usr/bin/env bash
# Signs Icepick.app, a standalone binary, or a .dmg on Linux: packaging/macos/sign.sh app|bin|dmg <path>.
# Default signing is ad hoc with hardened runtime. Set ICEPICK_SIGN_COMMAND to delegate to an external signer
# (or pass Developer ID options to rcodesign).
set -euo pipefail
what=$1 path=$2
if [[ -n ${ICEPICK_SIGN_COMMAND:-} ]]; then
  exec $ICEPICK_SIGN_COMMAND "$what" "$path"
fi
case $what in
  # No extra entitlements required: no JIT, no sandbox, no camera or microphone.
  app) options=(--code-signature-flags runtime --code-signature-flags Contents/MacOS/icepick:runtime) ;;
  bin) options=(--code-signature-flags runtime) ;;
  dmg) options=(--binary-identifier Icepick) ;;
  *) echo "app, bin or dmg" >&2; exit 2 ;;
esac
rcodesign=${RCODESIGN:-$(command -v rcodesign || echo "${ICEPICK_TOOLS:-$HOME/.cache/icepick-tools}/bin/rcodesign")}
said=$("$rcodesign" sign "${options[@]}" "$path" 2>&1) || { echo "$said" >&2; exit 1; }
