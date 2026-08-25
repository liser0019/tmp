# Ascend 950PR：Sparse KV Runtime + MemFabric DEVICE_URMA PD 分离复现指南

> 本文由原来的“单实例混部调试路径”复现步骤改写而来。
>
> 原步骤中的 `keep_device_kv_cache=true` 会让 Prefill 和 Decode 共用一个 vLLM
> 实例，并保留完整 NPU paged KV cache。它适合验证 Runtime Plan/Transfer 算子，
> 但不能证明 PD 分离和 HBM offload 已经生效。
>
> 本文目标是单台 A5 服务器、两张 NPU 上先跑通最小 PD：独立 P 进程负责
> Prefill，独立 D 进程负责 Decode，P 的 HBM KV 通过 MemFabric
> `DEVICE_URMA` 由 D 拉取；D 只保留固定 resident buffer，完整 main KV 位于
> Host DRAM pool。

## 0. 本次要验证的真实链路

```text
客户端
  │
  ▼
Layerwise PD Proxy
  │
  ├── Prefill 请求 ──► P（kv_producer，NPU 0）
  │                     │
  │                     ├─ 生成 main/indexer KV
  │                     ├─ 注册 P 侧 NPU KV Cache region
  │                     └─ 通过控制面通知 D 可以读取
  │
  └── Decode 请求 ───► D（kv_consumer，NPU 1）
                        │
                        ├─ DEVICE_URMA 从 P 拉取
                        │    main KV    → D Host DRAM pool
                        │    indexer KV → D NPU cache
                        ├─ SparseKvPlanRuntime
                        ├─ SparseKvTransferRuntime
                        │    Host DVA → resident NPU buffer
                        └─ Sparse Attention Decode
```

这条链路与旧调试模式的关键区别：

| 项目 | 旧单实例调试模式 | 本文 PD 模式 |
| --- | --- | --- |
| 服务进程 | 1 个 | P、D 两个独立进程 |
| `kv_role` | 无 | P=`kv_producer`，D=`kv_consumer` |
| P/D 传输 | 无 | MemFabric `DEVICE_URMA` |
| D 侧 sparse offload | 开启 | 开启 |
| `keep_device_kv_cache` | `true` | **`false`** |
| 完整 main KV | 仍留在 D HBM | D 侧放入 Host DRAM pool |
| HBM 验收 | 不具备 offload 意义 | D 侧不随请求完整 KV 线性增长 |

> 注意：本文是“第一次 A5 PD bring-up 指南”。本地提交环境没有 A5，所以下面的
> build、GB 级 KV Cache 注册和 PD E2E 仍需要在服务器验证，不能提前标为 PASS。

## 1. 固定本次服务器拓扑

第一轮不要直接做跨机、多 TP 或多 DP。先使用：

```text
一台 Ascend 950PR 服务器
一个 Docker 容器（host network）
NPU 0：Prefill
NPU 1：Decode
TP=1，DP=1
P HTTP：127.0.0.1:8023
D HTTP：127.0.0.1:8024
Proxy： 127.0.0.1:8022
P KV control base：20020
D KV control base：20050
AccOffload store base（仅 D）：18500
```

这样先消除跨机 NIC、路由和 HCCL 变量。单机双进程跑通后，再把
`127.0.0.1` 替换成 P、D、Proxy 三方可达的业务 IP 做跨机验证。

## 2. 创建干净 Docker

```bash
mkdir -p /home/hjh/workspace/kvoffload_pd/{src,run,logs,prof,venvs}

docker run -itd \
  --name kv-offload-pd-a5 \
  --hostname kv-offload-pd-a5 \
  --network host \
  --ipc shareable \
  --privileged \
  --shm-size 128g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /etc/hixlep:/etc/hixlep \
  -v /mnt/weights:/mnt/weights:ro \
  -v /home/hjh/workspace/kvoffload_pd:/workspace \
  vllm-ascend:dev-26.1.0.day20260618-A5-biaoka-py311-Ubuntu24.04-lts-x86_64 \
  bash

docker exec -it kv-offload-pd-a5 bash
```

进入容器后先确认至少两张卡可用：

```bash
npu-smi info
ss -lntp | grep -E ':8022|:8023|:8024|:8500|:18500|:20020|:20050' || true
```

如果端口已占用，先换一组端口；不要复用其他任务的 config-store 或 PD control
端口。

## 3. 创建 Python 环境

```bash
mkdir -p /workspace/venvs

python3.11 -m venv \
  --system-site-packages \
  /workspace/venvs/pd_urma_runtime

source /workspace/venvs/pd_urma_runtime/bin/activate
source /usr/local/Ascend/cann-9.1.0/set_env.sh
```

## 4. 克隆、构建并安装 release/1.2 MemFabric

这次不要再使用旧的 `simt_npu_lru_kvoffload` release/1.1.2 安装包。使用基于
官方 `release/1.2`、已经迁移 Runtime 算子和 URMA 支持的仓库：

```bash
cd /workspace/src

git clone \
  https://github.com/liser0019/pd_simt_multibatch.git \
  memfabric

cd /workspace/src/memfabric
git checkout main
git pull --ff-only
git submodule update --init --recursive

git status -sb
git rev-parse HEAD
```

本文整理时的参考 HEAD：

```text
70c9aff90ab8b42aaeb6a1e4b05b1da9c2ac4e4f
```

如远端 `main` 已有后续修复，以 `git pull --ff-only` 后的实际 HEAD 为准，并把
SHA 记录进测试报告。

> **配套版本要求：**该 MemFabric 提交为 `sparse_kv_load_runtime` Transfer ABI
> 新增了 `num_physical_blocks`，用于在 device 侧检查 block-table physical index
> 是否落在真实 Host KV pool 范围内。必须搭配本文后续指定的
> `vLLM-Ascend fit_pd0825@28aa568e` 使用；不要混用旧 vLLM-Ascend wrapper，
> 否则 Python/pybind 参数契约不一致。

> **A5 安装构建要求：**`70c9aff9` 将纯 AIV Copy/Transfer 与 mixed
> SIMD/SIMT Plan 分别交给 Bisheng 直接编译为 device library，避免 Plan 被
> `ascendc_library` 的 AIV-only auto-gen 路径错误配置。服务器安装时应确认日志中
> 同时生成 `libmf_hybm_accoffload_kernel_aiv.so` 和
> `libmf_hybm_accoffload_kernel_mixed.so`。

构建：

```bash
source /workspace/venvs/pd_urma_runtime/bin/activate
source /usr/local/Ascend/cann-9.1.0/set_env.sh

export SOC_VERSION=ascend950pr_957b
export ASCEND_AIV_NPU_ARCH=dav-c310
export ASCEND_SIMT_NPU_ARCH=dav-3510
export MF_ACC_OFFLOAD_KERNEL_IMPL=production

cd /workspace/src/memfabric
rm -rf build output

bash script/build_and_pack_run.sh \
  --build_mode RELEASE \
  --build_python ON \
  --xpu_type NPU \
  --build_test OFF
```

安装：

```bash
cd /workspace/src/memfabric

RUN_PKG="$(find output -maxdepth 1 -name 'memfabric_hybrid-*.run' -print -quit)"
test -n "$RUN_PKG"
bash "$RUN_PKG"

source /usr/local/memfabric_hybrid/set_env.sh
```

确认加载的是新包，并且顶层导出了 `TransDataOpType`：

```bash
python - <<'PY'
import inspect
import memfabric_hybrid
from memfabric_hybrid import TransferEngine, TransDataOpType

print("memfabric_hybrid =", inspect.getfile(memfabric_hybrid))
print("TransferEngine   =", TransferEngine)
print("DEVICE_URMA      =", TransDataOpType.DEVICE_URMA)
PY
```

如果这里不能导入 `TransDataOpType`，立即停止。常见原因是 Python/动态库仍加载
旧 1.1.2 安装，不要用复制旧 `.so` 的方式绕过。

## 5. 先验证本地 Runtime 两算子没有回归

这个测试只验证 D 侧本地数据面，不等价于 PD 成功，但应在 E2E 前先通过：

```bash
cd /workspace/src/memfabric

export MF_RUN_A5_SPARSE_KV_RUNTIME=1
export MF_ACC_OFFLOAD_PORT_BASE=18500

python test/python/acc_offload/test_sparse_kv_runtime_npu.py -v
```

预期能够看到：

```text
SparseKvPlanRuntime
→ SparseKvTransferRuntime
→ registered Host DVA
→ resident NPU KV
```

这个测试通过不能替代后面的 P 侧 GB 级 HBM registration 和 DEVICE_URMA
P→D transfer 验证。

## 6. 安装 vLLM 0.25.1

```bash
cd /workspace/src

git clone \
  --branch releases/v0.25.1 \
  --single-branch \
  https://github.com/vllm-project/vllm.git \
  vllm

cd /workspace/src/vllm
git checkout 752a3a504485790a2e8491cacbb35c137339ad34

source /workspace/venvs/pd_urma_runtime/bin/activate

VLLM_TARGET_DEVICE=empty \
python -m pip install --no-deps -e .
```

## 7. 克隆 vLLM-Ascend 并启用 DEVICE_URMA

```bash
cd /workspace/src

git clone \
  --branch fit_pd0825 \
  --single-branch \
  https://github.com/liser0019/vllm-ascend.git \
  vllm-ascend

cd /workspace/src/vllm-ascend
git checkout 28aa568eb6e2af8a42bc22f0aa26d59ecf2ae590
git submodule update --init --recursive
```

确认当前配套版本：

```bash
git branch --show-current
git rev-parse HEAD
rg -n 'num_physical_blocks' \
  vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py
```

预期分支为 `fit_pd0825`，HEAD 为 `28aa568e...`，并且 manager 会把真实 Host KV
physical block 数传给 MemFabric Runtime Transfer。

### 7.1 必须检查 MemFabric wrapper 是否显式选择 URMA

release/1.2 的 `TransferEngine.initialize()` 默认仍是 `SDMA`。PD 两端必须明确：

```python
data_op_type=TransDataOpType.DEVICE_URMA
```

检查：

```bash
cd /workspace/src/vllm-ascend

rg -n 'TransDataOpType|DEVICE_URMA|data_op_type' \
  vllm_ascend/distributed/kv_transfer/utils/memfabric_transfer_engine.py
```

截至本文指定的 `fit_pd0825@28aa568e`，该文件尚未显式选择
`data_op_type=TransDataOpType.DEVICE_URMA`，因此本步骤是当前复现流程的**必做步骤**。
先执行上面的 `rg`；如果确认源码仍没有 `DEVICE_URMA`，应用下面这个最小 patch。
如果后续远端提交已经包含完全相同的设置，则不要重复应用。

```bash
cd /workspace/src/vllm-ascend

git apply <<'PATCH'
diff --git a/vllm_ascend/distributed/kv_transfer/utils/memfabric_transfer_engine.py b/vllm_ascend/distributed/kv_transfer/utils/memfabric_transfer_engine.py
--- a/vllm_ascend/distributed/kv_transfer/utils/memfabric_transfer_engine.py
+++ b/vllm_ascend/distributed/kv_transfer/utils/memfabric_transfer_engine.py
@@
             from memfabric_hybrid import (  # type: ignore
+                TransDataOpType,
                 TransferEngine,
                 set_conf_store_tls,
                 set_log_level,
@@
             self._role,
             self._device_id,
+            data_op_type=TransDataOpType.DEVICE_URMA,
             store_server_role=MEMFABRIC_ROLE_PREFILL,
         )
PATCH

git diff --check
rg -n 'TransDataOpType|DEVICE_URMA|data_op_type' \
  vllm_ascend/distributed/kv_transfer/utils/memfabric_transfer_engine.py
```

> 这个 patch 是 PD 数据面选择，不是 Runtime Plan/Transfer 算法修改。若省略，代码会
> 继续使用兼容默认值 SDMA，无法验证同事提出的 DEVICE_URMA 路线。

### 7.2 构建安装 vLLM-Ascend

```bash
source /workspace/venvs/pd_urma_runtime/bin/activate
source /usr/local/Ascend/cann-9.1.0/set_env.sh
source /usr/local/memfabric_hybrid/set_env.sh

export VLLM_SRC=/workspace/src/vllm
export VLLM_ASCEND_SRC=/workspace/src/vllm-ascend
export PYTHONPATH="$VLLM_ASCEND_SRC:$VLLM_SRC:/usr/local/Ascend/cann-9.1.0/python/site-packages:/usr/local/Ascend/cann-9.1.0/opp/built-in/op_impl/ai_core/tbe:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe"

export SOC_VERSION=ascend950pr_957b
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

cd /workspace/src/vllm-ascend
rm -rf build dist ./*.egg-info vllm_ascend.egg-info

python -m pip install \
  --no-deps \
  --no-build-isolation \
  -v \
  -e . \
  2>&1 | tee /workspace/logs/vllm_ascend_pd_install.log
```

验证实际源码路径：

```bash
python - <<'PY'
import inspect
import importlib.metadata as md
import vllm
import vllm_ascend

print("vllm metadata =", md.version("vllm"))
print("vllm source   =", inspect.getfile(vllm))
print("ascend source =", inspect.getfile(vllm_ascend))
PY
```

## 8. 生成 P/D 共用环境脚本

```bash
cat > /workspace/run/pd_common_env.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

source /workspace/venvs/pd_urma_runtime/bin/activate
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null \
  || source /usr/local/Ascend/cann-9.1.0/set_env.sh
source /usr/local/memfabric_hybrid/set_env.sh

export VLLM_SRC=/workspace/src/vllm
export VLLM_ASCEND_SRC=/workspace/src/vllm-ascend
export PYTHONPATH="$VLLM_ASCEND_SRC:$VLLM_SRC:/usr/local/Ascend/cann-9.1.0/python/site-packages:/usr/local/Ascend/cann-9.1.0/opp/built-in/op_impl/ai_core/tbe:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe"

unset SOC_VERSION || true
unset ASCEND_CUSTOM_OPP_PATH || true
unset ASCEND_LAUNCH_BLOCKING || true

export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export VLLM_PLUGINS=ascend
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export VLLM_USE_V1=1
export VLLM_VERSION=0.25.1

export OMP_PROC_BIND=false
export OMP_NUM_THREADS=100
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# 单机双进程时让 connector 得到同一个可达 IP。
export VLLM_HOST_IP=127.0.0.1
export HCCL_IF_IP=127.0.0.1
export GLOO_SOCKET_IFNAME=lo
export TP_SOCKET_IFNAME=lo
export HCCL_SOCKET_IFNAME=lo

export VLLM_ASCEND_KV_TRANSFER_BACKEND=memfabric
export VLLM_ASCEND_MF_VERIFY=1
export VLLM_ASCEND_SFA_DEBUG=1

TORCH_LIB="$(python - <<'PY'
from pathlib import Path
import torch
print(Path(torch.__file__).resolve().parent / "lib")
PY
)"
export LD_LIBRARY_PATH="${MEMFABRIC_HYBRID_EXTEND_LIB_PATH:-}:$TORCH_LIB:${LD_LIBRARY_PATH:-}"
EOF

chmod +x /workspace/run/pd_common_env.sh
```

跨机时不能继续使用 `127.0.0.1` 和 `lo`，必须改为 P、D、Proxy 三方可达的
真实业务 IP/NIC。

## 9. 创建 Prefill（P）启动脚本

P 端必须使用普通 paged KV cache，并把它注册给 MemFabric；P 端自身不能开启
sparse offload。

```bash
cat > /workspace/run/start_glm5_pd_prefill.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
source /workspace/run/pd_common_env.sh

export ASCEND_RT_VISIBLE_DEVICES="${P_NPU_ID:-0}"

MODEL=/mnt/weights/GLM-5-mxw4a8-mtp-5L-portable
PORT="${P_PORT:-8023}"
LOG=/workspace/logs/glm5_pd_prefill.log

mkdir -p /workspace/logs

python -u -m vllm.entrypoints.cli.main serve \
  "$MODEL" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --served-model-name glm5-pd \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --max-num-seqs 2 \
  --max-num-batched-tokens 4096 \
  --block-size 128 \
  --gpu-memory-utilization 0.70 \
  --quantization ascend \
  --no-enable-prefix-caching \
  --trust-remote-code \
  --enforce-eager \
  --additional-config '{
    "enable_dsa_cp": false,
    "enable_sparse_sfa_c8": false,
    "enable_sparse_li_c8": false,
    "enable_kv_nz": false,
    "enable_context_parallel": false,
    "sparse_kv_offload_config": {
      "enabled": false
    }
  }' \
  --kv-transfer-config '{
    "kv_connector": "SFAPDCpuOffloadConnector",
    "kv_buffer_device": "npu",
    "kv_role": "kv_producer",
    "kv_parallel_size": 1,
    "kv_port": 20020,
    "kv_rank": 0,
    "kv_connector_extra_config": {
      "use_layerwise": true,
      "transfer_backend": "memfabric"
    }
  }' \
  2>&1 | tee "$LOG"
EOF

chmod +x /workspace/run/start_glm5_pd_prefill.sh
```

## 10. 创建 Decode（D）启动脚本

D 端才启用 Sparse KV offload。`keep_device_kv_cache=false` 是本次与旧调试模式
最关键的差异。

```bash
cat > /workspace/run/start_glm5_pd_decode.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
source /workspace/run/pd_common_env.sh

export ASCEND_RT_VISIBLE_DEVICES="${D_NPU_ID:-1}"

export VLLM_ASCEND_SPARSE_KV_LRU_BACKEND=npu
export VLLM_ASCEND_SPARSE_KV_COPY_BACKEND=sparse_copy
export VLLM_ASCEND_SPARSE_KV_RUNTIME=1
export MF_ACC_OFFLOAD_PORT_BASE="${MF_ACC_OFFLOAD_PORT_BASE:-18500}"

MODEL=/mnt/weights/GLM-5-mxw4a8-mtp-5L-portable
PORT="${D_PORT:-8024}"
LOG=/workspace/logs/glm5_pd_decode.log

mkdir -p /workspace/logs

python -u -m vllm.entrypoints.cli.main serve \
  "$MODEL" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --served-model-name glm5-pd \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --max-num-seqs 2 \
  --max-num-batched-tokens 4096 \
  --block-size 128 \
  --gpu-memory-utilization 0.70 \
  --quantization ascend \
  --no-enable-prefix-caching \
  --trust-remote-code \
  --enforce-eager \
  --additional-config '{
    "enable_dsa_cp": false,
    "enable_sparse_sfa_c8": false,
    "enable_sparse_li_c8": false,
    "enable_kv_nz": false,
    "enable_context_parallel": false,
    "sparse_kv_offload_config": {
      "enabled": true,
      "topk_buffer_size": 4096,
      "dram_size_per_dp_GB": 64,
      "keep_device_kv_cache": false
    }
  }' \
  --kv-transfer-config '{
    "kv_connector": "SFAPDCpuOffloadConnector",
    "kv_buffer_device": "npu",
    "kv_role": "kv_consumer",
    "kv_parallel_size": 1,
    "kv_port": 20050,
    "kv_rank": 1,
    "kv_connector_extra_config": {
      "use_layerwise": true,
      "transfer_backend": "memfabric"
    }
  }' \
  2>&1 | tee "$LOG"
EOF

chmod +x /workspace/run/start_glm5_pd_decode.sh
```

## 11. 创建 Layerwise PD Proxy 启动脚本

普通的 disaggregated proxy 不提供该 connector 使用的 layerwise metaserver；这里
必须使用 `load_balance_proxy_layerwise_server_example.py`。

```bash
cat > /workspace/run/start_glm5_pd_proxy.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
source /workspace/run/pd_common_env.sh

exec python \
  /workspace/src/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py \
  --host 127.0.0.1 \
  --port 8022 \
  --prefiller-hosts 127.0.0.1 \
  --prefiller-ports 8023 \
  --decoder-hosts 127.0.0.1 \
  --decoder-ports 8024 \
  2>&1 | tee /workspace/logs/glm5_pd_proxy.log
EOF

chmod +x /workspace/run/start_glm5_pd_proxy.sh
```

确认代理依赖存在：

```bash
python - <<'PY'
import fastapi
import httpx
import uvicorn
print("proxy dependencies: PASS")
PY
```

## 12. 启动顺序

当前 MemFabric wrapper 设置 `store_server_role=Prefill`，所以第一轮单机验证先启动
P，让 Prefill 角色创建 config store；然后启动 D 的 pull/read 线程，最后启动代理。

打开三个终端，依次执行。

终端 1：

```bash
P_NPU_ID=0 P_PORT=8023 \
bash /workspace/run/start_glm5_pd_prefill.sh
```

终端 2：等待 P 的 TransferEngine 初始化成功后：

```bash
D_NPU_ID=1 D_PORT=8024 MF_ACC_OFFLOAD_PORT_BASE=18500 \
bash /workspace/run/start_glm5_pd_decode.sh
```

终端 3：等待 P、D 的 `/health` 都成功后：

```bash
curl -f http://127.0.0.1:8023/health
curl -f http://127.0.0.1:8024/health

bash /workspace/run/start_glm5_pd_proxy.sh
```

如果 D 在等待 config store 时退出，不要反复改变启动顺序掩盖问题。先检查 P、D
日志里的 `store_url` 是否相同，以及 `127.0.0.1:8500` 是否已被其他任务占用。

## 13. 发送请求

请求必须发给 Proxy，而不是直接发给 P 或 D：

```bash
curl -sS \
  -w '\nHTTP_STATUS=%{http_code}\n' \
  http://127.0.0.1:8022/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glm5-pd",
    "prompt": "请用一句话介绍昇腾NPU。",
    "max_tokens": 8,
    "temperature": 0
  }'
```

先做 `max_tokens=2`，再依次做 `4`、`8`。每一步都保留 P、D、Proxy 三份日志。

## 14. 验收标准

### 14.1 启动阶段

P 日志至少应证明：

```text
MemFabric TransferEngine initialize 成功
data_op_type = DEVICE_URMA（通过源码检查和初始化日志确认）
MembPull P registered kv caches
实际 vLLM KV Cache region 注册成功
```

D 日志至少应证明：

```text
SFAPDCpuOffload D-side registered
CPU Host KV pool 初始化成功
keep_device_kv_cache = false
SparseKvLoadRuntime API 可用
```

### 14.2 请求阶段

一次完整请求必须出现：

```text
Proxy 先路由到 P
P 完成 Prefill 并发布 READ_READY
D 通过 MemFabric pull 读取 P 的 KV
D 完成 Decode
客户端 HTTP 200
```

### 14.3 数据面阶段

不能仅用“HTTP 200”判断 PD 成功。还需确认：

```text
P/D 均选择 DEVICE_URMA，而非默认 SDMA
P 注册的是实际 vLLM KV Cache HBM region
D main KV 的目标是 Host DRAM pool
D indexer KV 的目标是 NPU cache
D decode miss 走 SparseKvPlanRuntime + SparseKvTransferRuntime
```

可先打开校验日志：

```bash
export VLLM_ASCEND_MF_VERIFY=1
export VLLM_ASCEND_SFA_DEBUG=1
```

比较 P source 和 D destination 的 block checksum/metadata。

### 14.4 HBM 阶段

用另一个终端持续观察：

```bash
watch -n 1 npu-smi info
```

正确判断标准不是“每个请求结束 HBM 都下降”，因为 vLLM 会预分配固定 cache
pool；重点看 D 侧是否保持固定 resident/indexer buffer 水位，而不是随完整 prompt KV
按请求线性增长。

P 端在执行 Prefill 时仍需要它自己的 paged KV HBM pool；PD 的首要收益是让 D 端
不再保存完整 main KV。评估时应分别记录 P、D 两张卡，而不是把 P 的正常 KV
生产占用误判成 D 侧 offload 失败。

建议记录：

```text
服务空载 HBM
第 1 个请求后 HBM
第 2/4/8 个请求后 HBM
请求完成并释放后 HBM
Host DRAM pool 使用量
```

## 15. 首次失败时的定位顺序

### 15.1 `TransDataOpType` 导入失败

说明仍加载旧 MemFabric：

```bash
python - <<'PY'
import inspect
import memfabric_hybrid
print(inspect.getfile(memfabric_hybrid))
PY

ldd "$(python - <<'PY'
import memfabric_hybrid._pymf_transfer as m
print(m.__file__)
PY
)"
```

不要复制旧 `.so` 覆盖。

### 15.2 `address in use` / config-store 失败

区分两类 store：

```text
MF_ACC_OFFLOAD_PORT_BASE=18500
→ D 侧本地 AccOffload/Host pool 的 config-store

TransferEngine store（当前 wrapper 的 tcp://<hostname>，通常使用 8500）
→ P/D DEVICE_URMA session 发现
```

二者不是同一个端口。检查：

```bash
ss -lntp | grep -E ':8500|:18500'
```

### 15.3 小 tensor 注册成功、真实 KV Cache 注册失败

这不能归因成“MemFabric 完全不支持 950”。记录并检查：

```text
每个 merged storage region 的 ptr、size
是否 2 MiB/设备要求对齐
是否包含 view offset
是否跨 allocator segment
是否重复注册同一 storage
register_memory 返回码和 MemFabric error log
```

建议按以下大小递增验证：

```text
1 MiB
256 MiB
1 GiB
实际单个 KV Cache storage
全部 merged KV Cache regions
```

### 15.4 HTTP 200 但 HBM 仍线性增长

依次确认：

```text
D 的 keep_device_kv_cache 是否真的为 false
请求是否发给 Proxy，而不是单独 D
P 是否关闭 sparse_kv_offload_config
D 是否启用 sparse_kv_offload_config
main KV 是否落到 Host pool，而非 D paged main KV cache
是否只是 vLLM 固定 pool 预分配，而非请求级实际增长
```

### 15.5 507015 / MTE address out of range

重点检查 registered Host memory 的 DVA，不要把 CPU VA 传给 NPU kernel：

```text
Host full KV source
D2H destination
membership/metadata storage
```

日志中的 Python `.item()` 或其他同步算子可能只是异步报错落点，不一定是真正
fault operator。

## 16. 跨机扩展前必须完成的额外工作

单机双卡 PASS 后才能做跨机。跨机至少需要：

1. 把 `VLLM_HOST_IP`、`HCCL_IF_IP`、socket NIC 换成真实业务 IP/NIC；
2. P、D、Proxy 三方端口互通；
3. P/D 使用同一个完整 config-store URL；
4. 每个 MemFabric session ID 唯一；
5. 验证 URMA NIC/网口和设备拓扑；
6. 重新检查防火墙、容器 host network 与端口占用。

当前 vLLM wrapper 以本机 `get_ip()` 构造 store/session。它适合本文的单机双进程
bring-up；跨机前应正式增加显式的共同 store URL/session host 配置，不能让 P、D
各自连接自己的本地 store。

## 17. 最终记录模板

每次上机把下面内容填完整：

```text
Hardware:
  Ascend 950PR / A5
  P NPU:
  D NPU:

MemFabric:
  repo: https://github.com/liser0019/pd_simt_multibatch.git
  branch: main
  commit:
  TransDataOpType: DEVICE_URMA

vLLM:
  branch: releases/v0.25.1
  commit: 752a3a504485790a2e8491cacbb35c137339ad34

vLLM-Ascend:
  repo: https://github.com/liser0019/vllm-ascend.git
  branch: fit_pd0825
  commit:
  paired num_physical_blocks ABI: yes/no
  local DEVICE_URMA patch: yes/no

P:
  HTTP port: 8023
  KV port: 20020
  KV registration: PASS/FAIL

D:
  HTTP port: 8024
  KV port: 20050
  sparse runtime: 0/1
  keep_device_kv_cache: false

Proxy:
  port: 8022

Tests:
  native Runtime: PASS/FAIL
  P/D initialize: PASS/FAIL
  actual KV registration: PASS/FAIL
  max_tokens=2: PASS/FAIL
  max_tokens=4: PASS/FAIL
  max_tokens=8: PASS/FAIL
  HBM plateau: PASS/FAIL
```

## 18. 当前状态声明

这份指南已经把原“单实例混部 + keep device cache”命令改成真正的 P/D 角色、
MemFabric `DEVICE_URMA` 和 D 侧 `keep_device_kv_cache=false` 路径。但在完成服务器
测试前仍应标记：

```text
NEEDS_A5_BUILD
NEEDS_A5_RUNTIME_TEST
NEEDS_A5_REGISTER_MEMORY_TEST
NEEDS_PD_URMA_E2E_TEST
NEEDS_HBM_PLATEAU_VALIDATION
NEEDS_A5_PERFORMANCE_TEST
```

不要因为 native Runtime 算子测试通过，或 1 MiB NPU tensor 注册成功，就提前宣称
PD offload 已经跑通。
