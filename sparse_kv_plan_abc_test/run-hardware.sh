#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=1d8508dfb97b987a75f6091c62a8152325cc1c25
simt_tree=6b3d8e782788dbb5dcf452bca8e910dcc546229e
hardware_tree=898d2dd6e4456bd86b1527553b3190d1112d3c75
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: bash run-hardware.sh PREVIOUS_SOURCE_ROOT [PREVIOUS_INSTALL_RUN]" >&2
    exit 2
fi
root=$(realpath "$1")
previous_run=$(realpath "${2:-$root/run-no-tls}")
base_vendor="$previous_run/install-sparsekvabcbefore/vendors/sparsekvabcbefore_transformer"
simt_vendor="$previous_run/install-sparsekvabcafter/vendors/sparsekvabcafter_transformer"

fail() {
    printf '错误：%s\n' "$*" >&2
    exit 1
}
for vendor in "$base_vendor" "$simt_vendor"; do
    [[ -r "$vendor/op_api/lib/libcust_opapi.so" ]] || fail "没有找到已安装的 vendor：$vendor"
done
cann_env=${CANN_ENV:-}
if [[ -z "$cann_env" && -r "$root/environment.log" ]]; then
    cann_env=$(sed -n 's/^CANN_ENV=//p' "$root/environment.log" | sed -n '1p')
fi
if [[ -n "$cann_env" && "$cann_env" != "已加载" ]]; then
    [[ -r "$cann_env" ]] || fail "CANN 环境脚本不可读：$cann_env"
    set +u
    source "$cann_env"
    set -u
elif [[ -z "${ASCEND_HOME_PATH:-}${ASCEND_CANN_PACKAGE_PATH:-}" ]]; then
    fail "请通过 CANN_ENV 指定上次构建使用的 set_env.sh"
fi
python=${PYTHON:-}
if [[ -z "$python" && -r "$root/environment.log" ]]; then
    python=$(sed -n 's/^PYTHON=//p' "$root/environment.log" | sed -n '1p')
fi
python=$(command -v "${python:-python3}") || fail "找不到 Python，请设置 PYTHON"
export PATH="$(dirname "$python"):$PATH"
batch=${BATCH:-14}

work=$(mktemp -d "$root/hardware-comparison.XXXXXX")
out="$work/results"
mkdir -p "$out/tmp"
export TMPDIR="$out/tmp"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
printf '运行目录：%s\n' "$work"
git -C "$root/before" worktree add --detach "$work/source" "$base"
git -C "$work/source" apply --index --unidiff-zero "$here/abc-three-fixes.patch"
[[ $(git -C "$work/source" write-tree) == "$simt_tree" ]] || fail "SIMT 修复版源码树不匹配"
git -C "$work/source" apply --index --unidiff-zero "$here/abc-hardware-merge.patch"
[[ $(git -C "$work/source" write-tree) == "$hardware_tree" ]] || fail "硬件归并版源码树不匹配"
printf 'base=%s\nsimt_tree=%s\nhardware_tree=%s\n' "$base" "$simt_tree" "$hardware_tree" > "$out/source-identity.txt"

# Reuse the successfully built v1 cache without modifying its source or vendor.
cache=$(realpath "${CANN_3RD_LIB_PATH:-$root/after/third_party}")
deps="$work/third_party"
mkdir -p "$deps/pkg"
for dep in opbase catlass ops-tensor; do
    [[ -d "$cache/$dep" ]] || fail "上次的依赖缓存缺少 $cache/$dep"
    cp -a "$cache/$dep" "$deps/"
done
cann_cmake="$cache/cann-cmake"
if [[ ! -f "$cann_cmake/function/prepare.cmake" ]]; then
    cann_cmake="$root/after/build/_deps/cann-cmake-src"
fi
[[ -f "$cann_cmake/function/prepare.cmake" ]] || fail "找不到上次构建的 cann-cmake 源码"
cp -a "$cann_cmake" "$deps/cann-cmake"

copy_cached() {
    local filename=$1 destination=$2 expected=$3 file
    while IFS= read -r -d '' file; do
        if printf '%s  %s\n' "$expected" "$file" | sha256sum --check --status; then
            cp -a "$file" "$destination"
            return
        fi
    done < <(find "$cache" -type f -name "$filename" -print0)
    fail "依赖缓存缺少校验通过的 $filename，请检查 $cache 或设置 CANN_3RD_LIB_PATH"
}
copy_cached json-3.12.0.tar.gz "$deps/" 4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187
copy_cached abseil-cpp-20230802.1.tar.gz "$deps/" 987ce98f02eefbaf930d6e38ab16aa05737234d7afbab2d5c4ea7adbe50c28ed
copy_cached backport-CVE-2025-0838.patch "$deps/pkg/" a4e4ef6fc4f4c1ed871a3472c5e650068aaadaad2adfef2c8ccb00918bb36d8c
copy_cached protobuf-25.1.tar.gz "$deps/" 9bd87b8280ef720d3240514f884e56a712f2218f0d693b48050c836028940a42
if [[ -d "$cache/makeself" ]]; then
    cp -a "$cache/makeself" "$deps/"
else
    copy_cached makeself-release-2.5.0.tar.gz "$deps/" 705d0376db9109a8ef1d4f3876c9997ee6bed454a23619e1dbc03d25033e46ea
    copy_cached makeself-2.5.0.patch "$deps/pkg/" abb9efe26f95db61ce927a7d046ea2c73ec908cec984ea6316892b4c8b11d784
fi
# Eigen is only extracted by some targets. Keep its cache when available.
if [[ -n "$(find "$cache" -type f -name eigen-5.0.0.tar.gz -print -quit)" ]]; then
    copy_cached eigen-5.0.0.tar.gz "$deps/" 93f7f0462988b934e632a9fba58af55192ffceae38e8f46233f4f62cb1e79370
elif [[ -d "$cache/eigen-5.0.0" ]]; then
    cp -a "$cache/eigen-5.0.0" "$deps/"
elif [[ -d "$cache/eigen" ]]; then
    cp -a "$cache/eigen" "$deps/"
fi
(
    cd "$work/source"
    GIT_ALLOW_PROTOCOL=file bash build.sh --pkg --soc="${SOC:-ascend950}" --ops=sparse_kv_plan \
        --vendor_name=sparsekvabchw --cann_3rd_lib_path="$deps"
    shopt -s nullglob
    packages=(build_out/cann-ops-transformer-sparsekvabchw*.run)
    [[ ${#packages[@]} == 1 ]] || fail "没有找到唯一的硬件归并安装包"
    sha256sum "${packages[0]}" > "$out/hardware-package.sha256"
    mkdir -p "$work/install"
    bash "${packages[0]}" --install-path="$work/install"
) 2>&1 | tee "$work/build-hardware.log"

hardware_vendor="$work/install/vendors/sparsekvabchw_transformer"
record_vendor() {
    local role=$1 vendor=$2
    shift 2
    mkdir -p "$out/$role"
    "$python" "$here/check_package.py" "$vendor" "$@" > "$out/$role/kernel-metadata.log"
    find "$vendor" -type f \( -name 'libcust_opapi.so' -o -iname '*sparsekvplan*.o' -o \
        -iname '*sparsekvplan*.json' -o -name 'libcust_opmaster_rt2.0.so' \) -print0 |
        sort -z | xargs -0 -r sha256sum > "$out/$role/identity.sha256"
}
capture() (
    local role=$1 vendor=$2 version=$3 phase=$4
    mkdir -p "$out/$role"
    export ASCEND_CUSTOM_OPP_PATH="$vendor"
    export LD_LIBRARY_PATH="$vendor/op_api/lib:${LD_LIBRARY_PATH:-}"
    timeout --kill-after=10s "${CASE_TIMEOUT:-10m}" "$python" -u "$here/compare.py" \
        --version "$version" --phase "$phase" --skip-retry \
        --opapi "$vendor/op_api/lib/libcust_opapi.so" --output "$out/$role" \
        --device "${DEVICE:-0}" --batch "$batch" --warmup "${WARMUP:-5}" --repeat "${REPEAT:-20}" \
        2>&1 | tee "$out/$role/$phase.log"
)
npu-smi info > "$out/npu-before.log"
record_vendor base "$base_vendor"
record_vendor simt "$simt_vendor" --require-sync
record_vendor hardware "$hardware_vendor" --require-sync
capture base "$base_vendor" before normal
capture simt "$simt_vendor" after normal
capture hardware "$hardware_vendor" after normal
capture simt "$simt_vendor" after boundary
capture hardware "$hardware_vendor" after boundary
npu-smi info > "$out/npu-after.log"
"$python" "$here/report-hardware.py" "$out" --batch "$batch"
printf '报告：%s/report.md\n' "$out"
