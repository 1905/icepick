#!/usr/bin/env bash
# Check run.sh with stand-ins for test-backend-ops: ./test-run.sh [run.sh]. Needs no build and no GPU.
set -u
RUN=$(realpath "${1:-$(dirname "$0")/run.sh}")
DIR=$(mktemp -d); trap 'rm -rf "$DIR"' EXIT
bad=0

# expect <name> <0 or 1: run.sh has to succeed or fail> <text that the output must hold> <output and exit of the stand-in>
expect() {
    mkdir "$DIR/$1"; cp "$RUN" "$DIR/$1/run.sh"
    printf '#!/bin/bash\n%s\n' "$4" >"$DIR/$1/test-backend-ops"; chmod +x "$DIR/$1/test-backend-ops"
    out=$(BACKEND=CPU bash "$DIR/$1/run.sh" gemm 2>&1); rc=$?
    if [ $((rc != 0)) -eq "$2" ] && grep -qF -- "$3" <<<"$out"; then
        echo "ok   $1"
    else
        echo "BAD  $1: exit code $rc, wanted $([ "$2" = 0 ] && echo 0 || echo 'not 0') and \"$3\""; sed 's/^/     /' <<<"$out"; bad=1
    fi
}
G=$'\\033[1;32mOK\\033[0m' R=$'\\033[1;31mFAIL\\033[0m'
OK="printf '  MUL_MAT(type_a=f32,n=1): $G\n'"
END() { echo "printf '  $1/$2 tests passed\n  Backend CPU: $3\n0/1 backends passed\n$3\n'; exit $4"; }

expect all-ok           0 '# total: 2 ok, 0 failed'      "$OK; $OK; $(END 2 2 "$G" 0)"
expect wrong-numbers    1 'MUL_MAT(type_a=q8_0,n=2)'     "$OK; printf '[MUL_MAT] ERR = 0.1 > 0.0005   MUL_MAT(type_a=q8_0,n=2): $R\n'; $(END 1 2 "$R" 1)"
expect reason-is-shown  1 'ERR = 0.1 > 0.0005'           "$OK; printf '[MUL_MAT] ERR = 0.1 > 0.0005   MUL_MAT(type_a=q8_0,n=2): $R\n'; $(END 1 2 "$R" 1)"
expect nan              1 '1 ok, 1 failed'               "$OK; printf '[SILU] NaN at index 3 (CUDA0=nan CPU=1.0)   SILU(n=2): $R\n'; $(END 1 2 "$R" 1)"
expect inf              1 '1 ok, 1 failed'               "$OK; printf '[SILU] inf mismatch: CUDA0=inf CPU=1.0   SILU(n=2): $R\n'; $(END 1 2 "$R" 1)"
expect sentinel         1 '1 ok, 1 failed'               "$OK; printf 'sentinel mismatch: sent_1   SILU(n=2): $R\n'; $(END 1 2 "$R" 1)"
expect not-repeatable   1 '1 ok, 1 failed'               "$OK; printf '[SILU] not deterministic   SILU(n=2): $R\n'; $(END 1 2 "$R" 1)"
expect plain-fail       1 'SILU(n=2)'                    "$OK; printf '  SILU(n=2): $R\n'; $(END 1 2 "$R" 1)"
expect only-exit-code   1 'exit code 1'                  "$OK; $(END 1 1 "$R" 1)"
expect missing-case     1 'counts'                       "$OK; $(END 2 2 "$G" 0)"
expect no-summary       1 'counts'                       "$OK; exit 0"
expect crash            1 'CRASH gemm MUL_MAT(type_a=f32,n=1)' "$OK; exit 134"
expect nothing-ran      1 'no case ran'                  "$(END 0 0 "$G" 0)"
expect unsupported      0 'UNSUPPORTED gemm FOO(n=1)'    "$OK; printf '  FOO(n=1): not supported [CUDA0] \n'; $(END 1 1 "$G" 0)"
exit $bad
