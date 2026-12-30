#!/usr/bin/env bash
# Run the Qwen4-35B-A3B cases of test-backend-ops on the GPU against the CPU. Prints one line for each problem.
#
#   ./run.sh                 all groups, stops after 8 minutes
#   ./run.sh fusion gemm     only these groups (gemm conv attention recurrent fusion other)
#   BACKEND=CPU ./run.sh     check the cases without a GPU (CPU against CPU)
#
# Lines:  FAIL <group> <reason> <case>  the GPU result differs from the CPU result
#         CRASH <group> <case>          the program stopped in this case, the cases behind it did not run
#         TIMEOUT <group> <case>        the time budget ended in this case
#         ERROR <group> ...             the exit code or the counts of the program do not fit the cases read here
#         UNSUPPORTED <group> <case>    the GPU backend refuses the op, the model would run it on the CPU
# Exit code 0: no FAIL, CRASH, TIMEOUT or ERROR. Full output: logs/<group>.log and logs/<group>.err next to this script.
set -u

cd "$(dirname "$0")" || exit 2

BACKEND=${BACKEND:-CUDA0}
BUDGET=${BUDGET:-470}          # seconds for all groups together
GROUPS_ALL="fusion attention recurrent other conv gemm"
if [ $# -gt 0 ]; then GROUPS_RUN="$*"; else GROUPS_RUN=$GROUPS_ALL; fi

export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# a container often sees all cores of the host but may use only a few
if [ -z "${TEST_ARG_HARDWARE_CONCURRENCY:-}" ]; then
    cpus=$(nproc)
    if [ -r /sys/fs/cgroup/cpu.max ]; then
        read -r quota period < /sys/fs/cgroup/cpu.max
        if [ "$quota" != max ] && [ "$period" -gt 0 ] 2>/dev/null; then
            limit=$(( (quota + period - 1) / period ))
            [ "$limit" -lt "$cpus" ] && cpus=$limit
        fi
    fi
    export TEST_ARG_HARDWARE_CONCURRENCY=$cpus
fi

unbuffered=""
command -v stdbuf >/dev/null 2>&1 && unbuffered="stdbuf -o0"

mkdir -p logs
echo "test-backend-ops, set qwen4exp, backend $BACKEND, $TEST_ARG_HARDWARE_CONCURRENCY CPU threads, budget ${BUDGET}s"
[ -f BUILD ] && cat BUILD
if [ "$BACKEND" != CPU ] && command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
fi

start=$(date +%s)
n_ok=0; n_fail=0; n_crash=0; n_unsupported=0; bad=0

for g in $GROUPS_RUN; do
    left=$(( BUDGET - ($(date +%s) - start) ))
    if [ "$left" -le 5 ]; then
        echo "TIMEOUT $g (not started, the budget of ${BUDGET}s is used up)"
        n_crash=$((n_crash + 1))
        continue
    fi

    log=logs/$g.log
    t0=$(date +%s)
    TEST_BACKEND_OPS_SET=qwen4exp:$g timeout "$left" $unbuffered ./test-backend-ops -b "$BACKEND" > "$log" 2> "logs/$g.err"
    rc=$?
    t1=$(date +%s)

    # a case is "  OP(params): OK", without colours. The reason of a failed comparison is on the same line in front of the
    # case: "[OP] ERR = 0.1 > 0.0005   OP(params): FAIL". So every line that ends in FAIL counts, wherever the case starts,
    # except the two status lines at the end of the output
    clean=$(sed -e 's/\x1b\[[0-9;]*m//g' -e 's/[[:space:]]*$//' "$log")
    ok=$(printf '%s\n' "$clean" | grep -c '): OK$')
    failed=$(printf '%s\n' "$clean" | grep 'FAIL$' | grep -v -e '^FAIL$' -e '^  Backend .*: FAIL$')
    fail=$(printf '%s' "$failed" | grep -c '')
    unsupported=$(printf '%s\n' "$clean" | grep -c '^  .*): not supported')
    # the program's own count: "  <passed>/<run> tests passed"
    counts=$(printf '%s\n' "$clean" | sed -n 's|^  \([0-9]*/[0-9]*\) tests passed$|\1|p' | tail -1)

    [ "$fail" -gt 0 ] && printf '%s\n' "$failed" | sed -e "s/^ */FAIL $g /" -e 's/:* *FAIL$//'
    printf '%s\n' "$clean" | grep '^  .*): not supported' | sed -e "s/^  /UNSUPPORTED $g /" -e 's/: not supported.*$//'

    # 0: all passed, 1: some case failed, anything else: the program did not finish
    if [ "$rc" -ne 0 ] && [ "$rc" -ne 1 ]; then
        last=$(printf '%s\n' "$clean" | grep '^  [A-Z0-9_]*(' | tail -1 | sed -e 's/^  //' -e 's/): .*$/)/')
        if [ "$rc" -eq 124 ]; then
            echo "TIMEOUT $g ${last:-before the first case}"
        else
            reason=$(grep -iE 'error|assert|abort|fault' "logs/$g.err" | tail -1 | cut -c1-200)
            echo "CRASH $g ${last:-before the first case} (exit code $rc${reason:+, $reason})"
        fi
        n_crash=$((n_crash + 1))
    elif [ "$ok" -eq 0 ] && [ "$fail" -eq 0 ]; then
        echo "CRASH $g no case ran (exit code $rc), see $log"
        n_crash=$((n_crash + 1))
    elif [ "$counts" != "$ok/$((ok + fail))" ]; then
        echo "ERROR $g counts: the program says ${counts:-nothing}, the output has $ok/$((ok + fail)), see $log"
        n_crash=$((n_crash + 1))
    elif [ "$rc" -ne 0 ] && [ "$fail" -eq 0 ]; then
        echo "ERROR $g exit code $rc without a failed case, see $log"
        n_crash=$((n_crash + 1))
    fi
    [ "$rc" -eq 0 ] || bad=1

    echo "# $g: $ok ok, $fail failed, $unsupported unsupported, $((t1 - t0)) s"
    n_ok=$((n_ok + ok)); n_fail=$((n_fail + fail)); n_unsupported=$((n_unsupported + unsupported))
done

echo "# total: $n_ok ok, $n_fail failed, $n_unsupported unsupported, $n_crash stopped runs, $(( $(date +%s) - start )) s"
[ "$bad" -eq 0 ] && [ "$n_fail" -eq 0 ] && [ "$n_crash" -eq 0 ]
