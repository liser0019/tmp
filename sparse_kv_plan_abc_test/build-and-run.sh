#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ $# != 3 ]]; then
    echo "Usage: $0 BEFORE_SOURCE AFTER_SOURCE OUTPUT_DIR" >&2
    exit 2
fi
before=$(realpath "$1")
after=$(realpath "$2")
output=$(realpath -m "$3")
if [[ "$before" == "$after" || -e "$output" ]]; then
    echo "Use two separate source checkouts and a new output directory." >&2
    exit 2
fi
mkdir -p "$output"
soc=${SOC:-ascend950}
build() (
    source_tree=$1
    name=$2
    cd "$source_tree"
    bash build.sh --pkg --soc="$soc" --ops=sparse_kv_plan --vendor_name="$name"
    shopt -s nullglob
    packages=(build_out/cann-ops-transformer-"$name"*.run)
    if [[ ${#packages[@]} != 1 ]]; then
        echo "Expected exactly one $name installer in $PWD/build_out" >&2
        exit 1
    fi
    sha256sum "${packages[0]}" > "$output/$name-package.sha256"
    mkdir -p "$output/install-$name"
    bash "${packages[0]}" --install-path="$output/install-$name"
)
build "$before" sparsekvabcbefore 2>&1 | tee "$output/build-before.log"
build "$after" sparsekvabcafter 2>&1 | tee "$output/build-after.log"
bash "$here/run.sh" \
    "$output/install-sparsekvabcbefore/vendors/sparsekvabcbefore_transformer" \
    "$output/install-sparsekvabcafter/vendors/sparsekvabcafter_transformer" \
    "$output/results"
