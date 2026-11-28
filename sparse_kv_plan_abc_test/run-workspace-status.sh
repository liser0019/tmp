#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=1d8508dfb97b987a75f6091c62a8152325cc1c25
before_tree=898d2dd6e4456bd86b1527553b3190d1112d3c75
after_tree=366bbf6d4537dac00db4a7bac60faf19441b6fa5
old_api_tree=050e66c40678e7fcae4163dedfba78f5639ccf70
new_api_tree=5d0134bf8b13adccb89590bb34aefb4e993c2cfb
compare_api=false
if [[ ${1:-} == --compare-write-api ]]; then
    compare_api=true
    shift
fi
if [[ $# != 1 ]]; then
    echo 'Usage: bash run-workspace-status.sh PREVIOUS_HARDWARE_COMPARISON_DIR' >&2
    echo '       bash run-workspace-status.sh --compare-write-api PREVIOUS_WORKSPACE_STATUS_DIR' >&2
    exit 2
fi

fail() {
    printf '错误：%s\n' "$*" >&2
    exit 1
}

previous=$(realpath "$1")
root=$(dirname "$previous")
cache=$(realpath "${CANN_3RD_LIB_PATH:-$previous/third_party}")
if [[ $compare_api == true ]]; then
    source_repo="$previous/source-after"
    before="$previous/install-after/vendors/sparsekvabcstatus_transformer"
    [[ -r "$before/op_api/lib/libcust_opapi.so" ]] || fail "找不到上次验收的旧 API 版：$before"
    [[ $(git -C "$source_repo" write-tree) == "$old_api_tree" ]] || fail '旧 API 版源码树不匹配'
    sha256sum --check --status "$previous/results/after/identity.sha256" || fail '旧 API 版安装产物校验失败'
    run_prefix=gm-write-api
    perf=${PERF:-1}
else
    source_repo="$previous/source"
    [[ $(git -C "$source_repo" write-tree) == "$before_tree" ]] || fail '上次的硬件归并源码树不匹配'
    run_prefix=workspace-status
    perf=${PERF:-0}
fi
[[ -r "$cache/cann-cmake/function/prepare.cmake" ]] || fail "找不到上次构建的依赖缓存：$cache"

cann_env=${CANN_ENV:-}
python=${PYTHON:-}
if [[ -r "$root/environment.log" ]]; then
    cann_env=${cann_env:-$(sed -n 's/^CANN_ENV=//p' "$root/environment.log" | sed -n '1p')}
    python=${python:-$(sed -n 's/^PYTHON=//p' "$root/environment.log" | sed -n '1p')}
fi
if [[ -n "$cann_env" && "$cann_env" != 已加载 ]]; then
    [[ -r "$cann_env" ]] || fail "CANN 环境脚本不可读：$cann_env"
    set +u
    source "$cann_env"
    set -u
elif [[ -z "${ASCEND_HOME_PATH:-}${ASCEND_CANN_PACKAGE_PATH:-}" ]]; then
    fail '请通过 CANN_ENV 指定上次构建使用的 set_env.sh'
fi
python=$(command -v "${python:-python3}") || fail '找不到 Python，请设置 PYTHON'
export PATH="$(dirname "$python"):$PATH"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}

work=$(mktemp -d "$root/$run_prefix.XXXXXX")
out="$work/results"
mkdir -p "$out"/{before,after,tmp} "$work/third_party"
export TMPDIR="$out/tmp"
printf '运行目录：%s\n' "$work"
# Reuse the previous build cache, including the verified packaging dependencies.
cp -a --reflink=auto "$cache/." "$work/third_party/"
: > "$out/source-identity.txt"

build_vendor() (
    local role=$1 name=$2 expected_tree=$3
    local source_dir="$work/source-$role" install_dir="$work/install-$role" patch
    local -a patches=(abc-three-fixes abc-hardware-merge)
    if [[ $role == after ]]; then
        patches+=(abc-workspace-status)
    fi
    git -C "$source_repo" worktree add --detach "$source_dir" "$base"
    for patch in "${patches[@]}"; do
        git -C "$source_dir" apply --index --unidiff-zero "$here/$patch.patch"
    done
    [[ $(git -C "$source_dir" write-tree) == "$expected_tree" ]] || fail "$role 源码树不匹配"
    git -C "$source_dir" apply --index "$here/abc-explicit-tiling-key-zero.patch"
    local status_kernel=attention/sparse_kv_plan/op_kernel/sparse_kv_plan.cpp
    "$python" "$here/apply-workspace-status-dcache.py" "$source_dir/$status_kernel" "$role"
    git -C "$source_dir" add "$status_kernel"
    if [[ $compare_api == true ]]; then
        [[ $(git -C "$source_dir" write-tree) == "$old_api_tree" ]] || fail '旧 API 版重建源码树不匹配'
        git -C "$source_dir" apply --index --unidiff-zero "$here/abc-current-gm-write-api.patch"
        [[ $(git -C "$source_dir" write-tree) == "$new_api_tree" ]] || fail '新 API 版源码树与 5e1ff528 不一致'
    fi
    printf '%s_base_tree=%s\n%s_build_tree=%s\n' "$role" "$expected_tree" "$role" \
        "$(git -C "$source_dir" write-tree)" >> "$out/source-identity.txt"

    cd "$source_dir"
    GIT_ALLOW_PROTOCOL=file bash build.sh --pkg --soc="${SOC:-ascend950}" --ops=sparse_kv_plan \
        --vendor_name="$name" --cann_3rd_lib_path="$work/third_party"
    shopt -s nullglob
    packages=(build_out/cann-ops-transformer-"$name"*.run)
    [[ ${#packages[@]} == 1 ]] || fail "没有找到唯一的 $role 安装包"
    sha256sum "${packages[0]}" > "$out/$role/package.sha256"
    mkdir -p "$install_dir"
    bash "${packages[0]}" --install-path="$install_dir"
)

if [[ $compare_api == true ]]; then
    printf 'before_build_tree=%s\n' "$old_api_tree" > "$out/source-identity.txt"
    build_vendor after sparsekvabcgmwrite "$after_tree" 2>&1 | tee "$work/build-after.log"
    after="$work/install-after/vendors/sparsekvabcgmwrite_transformer"
else
    build_vendor before sparsekvabcstatusbefore "$before_tree" 2>&1 | tee "$work/build-before.log"
    build_vendor after sparsekvabcstatus "$after_tree" 2>&1 | tee "$work/build-after.log"
    before="$work/install-before/vendors/sparsekvabcstatusbefore_transformer"
    after="$work/install-after/vendors/sparsekvabcstatus_transformer"
fi
for role in before after; do
    vendor=${!role}
    [[ -r "$vendor/op_api/lib/libcust_opapi.so" ]] || fail "找不到 vendor：$vendor"
    "$python" "$here/check_package.py" "$vendor" --require-sync > "$out/$role/kernel-metadata.log"
    find "$vendor" -type f \( -name 'libcust_opapi.so' -o -iname '*sparsekvplan*.o' -o -iname '*sparsekvplan*.json' \) \
        -print0 | sort -z | xargs -0 -r sha256sum > "$out/$role/identity.sha256"
done
npu-smi info > "$out/npu-before.log"

run_vendor() (
    local vendor=$1 script=$2
    shift 2
    export ASCEND_CUSTOM_OPP_PATH="$vendor"
    export LD_LIBRARY_PATH="$vendor/op_api/lib:${LD_LIBRARY_PATH:-}"
    timeout --kill-after=10s "${CASE_TIMEOUT:-10m}" "$python" -u "$here/$script" \
        --opapi "$vendor/op_api/lib/libcust_opapi.so" --device "${DEVICE:-0}" "$@"
)

status_rc=0
for role in before after; do
    expect=cleared
    if [[ $role == before && $compare_api == false ]]; then expect=stale; fi
    if ! run_vendor "${!role}" check_workspace_status.py --expect "$expect" 2>&1 | tee "$out/$role/status.log"; then
        status_rc=1
    fi
done
printf '状态测试日志：%s/{before,after}/status.log\n' "$out"
if (( status_rc != 0 )); then exit "$status_rc"; fi
printf '%s\n' 'WORKSPACE_STATUS_REGRESSION_PASSED'

if [[ $perf == 1 ]]; then
    for role in before after; do
        run_vendor "${!role}" compare.py --version "$role" --phase normal --skip-retry --output "$out/$role" \
            --batch "${BATCH:-14}" --warmup "${WARMUP:-5}" --repeat "${REPEAT:-20}" \
            2>&1 | tee "$out/$role/performance.log"
    done
    "$python" "$here/report.py" "$out" --normal-only
    printf '性能报告：%s/report.md\n' "$out"
fi
npu-smi info > "$out/npu-after.log"
if [[ $compare_api == true ]]; then
    printf '%s\n' 'GM_WRITE_API_COMPARISON_PASSED'
fi
