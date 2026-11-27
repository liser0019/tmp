#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ $# != 3 ]]; then
    echo "Usage: $0 BEFORE_VENDOR AFTER_VENDOR OUTPUT_DIR" >&2
    exit 2
fi
before=$(realpath "$1")
after=$(realpath "$2")
output=$(realpath -m "$3")
python=${PYTHON:-python3}
device=${DEVICE:-0}
batch=${BATCH:-14}
warmup=${WARMUP:-5}
repeat=${REPEAT:-20}
if [[ -e "$output" ]]; then
    echo "Choose a new output directory. Existing results: $output" >&2
    exit 2
fi
for vendor in "$before" "$after"; do
    test -f "$vendor/op_api/lib/libcust_opapi.so"
done
mkdir -p "$output"/{before,after,tmp}
export TMPDIR="$output/tmp"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
printf '%s\n' "$batch" > "$output/batch.txt"
npu-smi info > "$output/npu-before.log"
for version in before after; do
    vendor=${!version}
    find "$vendor" -type f \( -name 'libcust_opapi.so' -o -iname '*sparsekvplan*.o' -o -iname '*sparsekvplan*.json' -o -name 'libcust_opmaster_rt2.0.so' \) -print0 |
        sort -z | xargs -0 -r sha256sum > "$output/$version/identity.sha256"
done
run() (
    version=$1
    phase=$2
    vendor=${!version}
    export ASCEND_CUSTOM_OPP_PATH="$vendor"
    export LD_LIBRARY_PATH="$vendor/op_api/lib:${LD_LIBRARY_PATH:-}"
    timeout --kill-after=10s "${CASE_TIMEOUT:-10m}" "$python" -u "$here/compare.py"         --version "$version" --phase "$phase" --opapi "$vendor/op_api/lib/libcust_opapi.so"         --output "$output/$version" --device "$device" --batch "$batch"         --warmup "$warmup" --repeat "$repeat"
)
"$python" "$here/check_package.py" "$before" | tee "$output/before/kernel-metadata.log"
"$python" "$here/check_package.py" "$after" --require-sync | tee "$output/after/kernel-metadata.log"
run before normal 2>&1 | tee "$output/before/normal.log"
run after normal 2>&1 | tee "$output/after/normal.log"
run after boundary 2>&1 | tee "$output/after/boundary.log"
run after streams 2>&1 | tee "$output/after/streams.log"
if [[ ${PROBE_BEFORE:-0} == 1 ]]; then
    if ! run before boundary 2>&1 | tee "$output/before/boundary.log"; then
        echo "Baseline boundary probe failed. See before/boundary.log." | tee "$output/before/known-failure.txt"
    fi
fi
npu-smi info > "$output/npu-after.log"
"$python" "$here/report.py" "$output"
