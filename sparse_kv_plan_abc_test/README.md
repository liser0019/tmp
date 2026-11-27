# SparseKvPlan ABC 修复前后对照

本目录含自包含的合成输入、CPU 参考、ACLNN 启动器和性能报告脚本。使用两个独立 vendor，在各自的 Python 进程里加载。算子源码及补丁通过原工程或内部传输准备。

## 环境

- Ascend950，CANN 9.2.1，能运行 PyTorch 和 `torch_npu` profiler 的 Python，安装 NumPy。
- 默认测试逻辑设备 0。保持测试期间设备空闲。
- 默认 Batch14。边界工况要求四 AIV／请求。报告会核对为 `4 × Batch` 个 block。若设备可用 AIV 不足，适当降低 `BATCH`。双流测试需要 Batch 对应的两个四核 launch 能接近或超过设备总核数时才覆盖抢核压力。

## 已有两个 vendor

在测试机加载 CANN。把两个路径替换为对应安装目录下含 `op_api/lib/libcust_opapi.so` 的 vendor 根目录。

```bash
source /usr/local/Ascend/cann-9.2.1/set_env.sh
cd sparse_kv_plan_abc_test
DEVICE=0 BATCH=14 WARMUP=5 REPEAT=20 bash run.sh \
  /workspace/before/vendors/BEFORE_TRANSFORMER \
  /workspace/after/vendors/AFTER_TRANSFORMER \
  /workspace/abc_validation_01
```

## 从源码构建后测试

准备两个独立的 `ops-transformer` checkout，修复前对应 `1d8508df`，修复后在其基础上应用修复补丁。若只拿到了上游 `ec1b2888`，先分别应用内部交付的 ABC 基线补丁，再仅在 after 应用三项修复的补丁。从标准构建入口编译，分别安装到本次结果目录。该步骤需要 CANN 编译工具链。

```bash
source /usr/local/Ascend/cann-9.2.1/set_env.sh
DEVICE=0 BATCH=14 WARMUP=5 REPEAT=20 bash build-and-run.sh \
  /workspace/ops-transformer-before \
  /workspace/ops-transformer-after \
  /workspace/abc_validation_02
```

可覆盖 `PYTHON`、`DEVICE`、`BATCH`、`WARMUP`、`REPEAT` 和 `CASE_TIMEOUT`。环境变量 `SOC` 影响源码构建，默认 `ascend950`。输出路径需为新目录。

## 验证与报告

开跑前读取两个 vendor 的设备元数据。修复版至少应包含一个已启用硬同步的 kernel，否则停止。

- MTP3 和 MTP7 采用相同的有序 TopK、冷启动和满缓存初态。CPU 参考检查每个 query 位置的槽号、缓存、LRU、miss 有效前缀和尾部、模式及 resident 页。计时前后还检查只读输入和保护区。
- 每个性能样本前恢复相同初态。只计精确匹配的目标 `SparseKvPlan` 设备 kernel Duration，检查样本数、Step Id 和 Block Num。
- 修复前记录可重现的旧错误状态。修复后覆盖拒绝后复用同一 workspace、请求变为不活跃及零有效行。
- 修复版运行 MTP7 超限输入及 4095、4096 条边界。另用两个独立 stream 和独立状态检查并发执行。
- 默认仅给修复版执行超限和多流工况。专用测试设备可设置 `PROBE_BEFORE=1` 重现旧版超限。旧版可能报设备错误或挂起，脚本保留日志，只有通过 CPU 门禁的工况才进入性能对照。
- `report.md` 为汇总，`before/` 和 `after/` 保留库及设备对象身份、日志、逐样本时长和 profiler CSV。源码构建模式下它们位于输出目录的 `results/`。
