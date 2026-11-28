#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
base=1d8508dfb97b987a75f6091c62a8152325cc1c25
fixed_tree=6b3d8e782788dbb5dcf452bca8e910dcc546229e
source_url=https://gitcode.com/lingyuehjh/ops-transformer.git
source_branch=hjh_sparse_offload

usage() {
    cat <<'EOF'
Usage: bash one-click.sh [--prepare-only] [NEW_OUTPUT_DIR]

Default: create a run directory under /workspace/tmp, fetch the pinned
ops-transformer source, build both ABC variants, and run the comparison.

Options:
  --prepare-only    Fetch both source trees and verify the repair patch.
  -h, --help        Show this help.

Environment:
  DEVICE=0 BATCH=14 WARMUP=5 REPEAT=20
  CANN_ENV          Override the detected CANN set_env.sh.
  PYTHON            Python executable with numpy, torch and torch_npu.
  RUN_ROOT          Parent for the auto-created directory (default /workspace/tmp).
EOF
}

fail() {
    printf '错误：%s\n' "$*" >&2
    exit 1
}

prepare_only=false
case ${1:-} in
    -h|--help) usage; exit 0 ;;
    --prepare-only) prepare_only=true; shift ;;
    -*) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi

if (( $# == 1 )); then
    [[ ! -e "$1" ]] || fail "结果目录已存在，请指定新目录：$1"
    mkdir -p -- "$1"
    root=$(cd "$1" && pwd)
else
    run_root=${RUN_ROOT:-/workspace/tmp}
    mkdir -p -- "$run_root"
    root=$(mktemp -d "$(cd "$run_root" && pwd)/abc-validation.XXXXXX")
fi
printf '运行目录：%s\n' "$root"

if [[ "$prepare_only" == false ]]; then
    cann_env=${CANN_ENV:-}
    if [[ -z "$cann_env" ]]; then
        for candidate in \
            /usr/local/Ascend/cann-9.2.1/set_env.sh \
            /usr/local/Ascend/cann-9.2.1/bin/setenv.bash \
            /usr/local/Ascend/cann-9.2.0/set_env.sh \
            /usr/local/Ascend/cann-9.2.0/bin/setenv.bash \
            /usr/local/Ascend/ascend-toolkit/9.2.1/bin/setenv.bash \
            /usr/local/Ascend/ascend-toolkit/9.2.0/bin/setenv.bash \
            /usr/local/Ascend/ascend-toolkit/set_env.sh \
            /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash \
            /usr/local/Ascend/cann/set_env.sh \
            /usr/local/Ascend/cann/latest/set_env.sh; do
            if [[ -r "$candidate" ]]; then
                cann_env=$candidate
                break
            fi
        done
    fi
    if [[ -n "$cann_env" ]]; then
        [[ -r "$cann_env" ]] || fail "CANN 环境脚本不可读：$cann_env"
        set +u
        source "$cann_env"
        set -u
    elif [[ -z "${ASCEND_HOME_PATH:-}${ASCEND_CANN_PACKAGE_PATH:-}" ]]; then
        fail "未找到 CANN 环境。安装 CANN 工具链后，以 CANN_ENV=/实际路径/set_env.sh 指定。"
    fi

    for cmd in cmake gcc g++ npu-smi; do
        command -v "$cmd" >/dev/null || fail "环境中缺少 $cmd"
    done
    if ! command -v bisheng >/dev/null && ! command -v ccec >/dev/null && ! command -v asc_opc >/dev/null; then
        fail "未找到 Ascend 编译器，请检查 CANN 开发工具链及 CANN_ENV。"
    fi
    export PYTHON
    PYTHON=$(command -v "${PYTHON:-python3}") || fail "未找到 Python，请设置 PYTHON=/路径/python3"
    export PATH
    PATH="$(dirname "$PYTHON"):$PATH"
    {
        printf 'CANN_ENV=%s\nPYTHON=%s\n' "${cann_env:-已加载}" "$PYTHON"
        "$PYTHON" - <<'PY'
import os
import sys

try:
    import numpy
    import torch
    import torch_npu
    import torch_npu.profiler
except (ImportError, OSError) as exc:
    sys.exit(f"请用 PYTHON 指定与当前 CANN 匹配且已安装 numpy、torch、torch_npu 的 Python。{exc}")

device = int(os.environ.get("DEVICE", "0"))
count = torch.npu.device_count()
if not 0 <= device < count:
    sys.exit(f"逻辑设备 {device} 不可用。PyTorch 当前看到 {count} 张卡。")
print(f"Python {sys.version.split()[0]}, numpy {numpy.__version__}, "
      f"torch {torch.__version__}, torch_npu {torch_npu.__version__}, device {device}/{count}")
PY
        npu-smi info
    } 2>&1 | tee "$root/environment.log"
fi

{
    git clone --depth 1 --single-branch --branch "$source_branch" "$source_url" "$root/before"
    if ! git -C "$root/before" cat-file -e "${base}^{commit}" 2>/dev/null; then
        if ! git -C "$root/before" fetch --depth 1 origin "$base"; then
            git -C "$root/before" fetch --unshallow origin "$source_branch"
        fi
    fi
    git -C "$root/before" switch --detach "$base"
    git -C "$root/before" worktree add --detach "$root/after" "$base"
    git -C "$root/after" apply --index --check --unidiff-zero "$here/abc-three-fixes.patch"
    git -C "$root/after" apply --index --unidiff-zero "$here/abc-three-fixes.patch"
    actual_tree=$(git -C "$root/after" write-tree)
    [[ "$actual_tree" == "$fixed_tree" ]] || fail "修复后源码树不符：$actual_tree"
    printf 'before_commit=%s\nafter_tree=%s\n' "$base" "$actual_tree" | tee "$root/source-identity.txt"
} 2>&1 | tee "$root/prepare.log"

if [[ "$prepare_only" == true ]]; then
    printf '两版源码准备完成：%s/{before,after}\n' "$root"
    exit 0
fi

bash "$here/build-and-run.sh" "$root/before" "$root/after" "$root/run" 2>&1 | tee "$root/launcher.log"
printf '最终报告：%s/run/results/report.md\n' "$root"
