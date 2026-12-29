#!/bin/bash
# part.sh STEP: the shell of the test steps in workflows/tests.yml. STEP is the file GitHub writes with the step's command. A step
# that runs a test file runs in one of the PARTS jobs, by turns; every other step (packages, compiling) runs in all of them.
set -eo pipefail
if grep -q 'tests/test_' "$1"; then
    n=$(cat "$RUNNER_TEMP/test_steps" 2>/dev/null || echo 0); echo $((n + 1)) > "$RUNNER_TEMP/test_steps"
    if [ $((n % PARTS)) -ne "$PART" ]; then echo "runs in part $((n % PARTS + 1))"; exit 0; fi
fi
. "$1"
