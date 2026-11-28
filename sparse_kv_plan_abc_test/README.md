# SparseKvPlan ABC 修复前后对照

本目录比较原 ABC 联合 Plan 和应用三项修复后的 ABC 联合 Plan。两版使用相同的有序 TopK、缓存初态和 ACLNN 接口。

## 验证 DCache 写入 API 改名

```bash
DEVICE=0 bash sparse_kv_plan_abc_test/run-workspace-status.sh --compare-write-api \
  /workspace/tmp/abc-validation.YO793j/workspace-status.nojmqW
```

脚本复用上次已通过专项测试的 `install-after` 及构建缓存。新安装包按 GitCode 提交 `5e1ff528` 构建。两版都已修复跟随行状态残留，源码只差六处 GM 写入 API 名称。`before` 使用 `WriteGmByPassDCache`，`after` 使用 `WriteGmBypassDCache`。

两版都应通过 batch 1／33 的 MTP0→MTP1 状态专项。默认随后采集 MTP3／7 冷热耗时，batch 14、预热 5 次、正式采样 20 次。设 `PERF=0` 可只测正确性。结果保存在新建的 `gm-write-api.XXXXXX` 目录，结束标记为 `GM_WRITE_API_COMPARISON_PASSED`。

## 验证 MTP 切换时的 workspace 状态刷新

```bash
DEVICE=0 bash sparse_kv_plan_abc_test/run-workspace-status.sh \
  /workspace/tmp/abc-validation.YO793j/hardware-comparison.Qd654R
```

脚本复用上次硬件归并对照的源码和构建依赖，用相同的显式 `TILING_KEY_IS(0)` 分派和逐字绕过 DCache 的状态写回，构建硬件归并基线和状态修复版 `59a3e8fb`。两版分别安装在本次运行目录下，默认沿用上次的 CANN 和 Python 设置。

- 固定总行数并复用同一块 `plan_workspace`。第 1 行（下标从 0 开始）在 MTP0 是组首行，切到 MTP1 后是跟随行。专项测试覆盖直接预置 `-1` 和真实 MTP0 拒绝写入 `-1` 两条用例。
- 修复前预期复现跟随行残留 `-1`，修复后所有状态行应恢复到 `INT32_MAX`。两版的有效调用均校验 CPU 参考输出，检查 workspace 保护区。MTP1 的 batch 1／33 分别覆盖 56／64 AIV 环境下的协作和单 AIV 分派。
- 成功标记为 `WORKSPACE_STATUS_REGRESSION_PASSED`。结果目录为脚本打印的 `workspace-status.XXXXXX`，其中包含 `build-before.log`、`build-after.log` 和 `results/{before,after}/status.log`。
- 需要同时比较常规性能时，设置 `PERF=1`。同场采集两版 MTP3／7 冷热工况，默认 batch 14、预热 5 次、采样 20 次，生成 `results/report.md`。

## 复用上次构建，追加硬件归并对照

如果已经编译并安装原 ABC 和 SIMT 修复版，使用同一份源码和依赖缓存，只编译硬件归并版。

```bash
DEVICE=4 bash sparse_kv_plan_abc_test/run-hardware.sh /workspace/tmp/abc-validation.YO793j
```

脚本默认从上次运行目录的 `run-no-tls` 读取两个已安装的 vendor，从 `after/third_party` 读取依赖缓存。安装目录不同可通过第二个位置参数指定，缓存不同可通过 `CANN_3RD_LIB_PATH` 指定。CANN 和 Python 优先沿用上次 `environment.log` 的配置，也可指定 `CANN_ENV` 和 `PYTHON`。源码从已有 `before` worktree 取得，无需重新克隆 GitCode。

- 常规 MTP3／7 冷热由三版同场对照。MTP7 超限及 4095／4096 临界输入只比较 SIMT 和硬件两条修复路线。
- 硬件版把过长中间队列拆成对齐的小段，交给一次二级 `MrgSort`。比较结果覆盖 Plan 的 CPU 参考校验、P50/P95、输入输出指纹和实际 Block Num。
- 默认 `BATCH=14 WARMUP=5 REPEAT=20`。临界用例需四 AIV／请求。完整报告在脚本打印的新 `hardware-comparison.XXXXXX/results/report.md`，相邻目录保留构建日志、原始 CSV 和设备对象校验和。
- 性能入口仅执行有效输入，原 `run.sh` 仍保留拒绝后重试和多流门禁。已知上一轮 SIMT 版的 `retry-b2` 未通过，需要独立定位。

## 从 GitHub 测试分支一键构建并测试

```bash
DEVICE=0 bash sparse_kv_plan_abc_test/one-click.sh
```

脚本自动从 GitCode 拉取 `lingyuehjh/ops-transformer`，固定到 `1d8508dfb97b987a75f6091c62a8152325cc1c25`。它创建 before、after 两份源码，在 after 应用本目录的补丁，并验证其源码树与 `fccb7100` 一致。随后分别构建、安装两版 vendor，再采集正确性与性能。结果留在启动时打印的 `/workspace/tmp/abc-validation.XXXXXX`，报告路径为其下的 `run/results/report.md`。

- 设备侧需要 Ascend950、已安装的 CANN 开发工具链、驱动，以及能导入 NumPy、PyTorch 和 `torch_npu` profiler 的 Python。脚本会在构建前检查这些依赖。
- 自动查找常见的 CANN 9.2.1、9.2.0 和默认安装路径。9.2.0 的设备构建兼容性以服务器日志为准。指定环境或 Python 时，可以用 `CANN_ENV=/path/to/set_env.sh PYTHON=/path/to/python3 DEVICE=0 bash sparse_kv_plan_abc_test/one-click.sh`。
- 默认 `BATCH=14 WARMUP=5 REPEAT=20`。边界工况要求四 AIV／请求，报告核对实际 Block Num。可设 `RUN_ROOT=/另一个目录`，或者把一个新目录作为脚本的位置参数。
- `bash sparse_kv_plan_abc_test/one-click.sh --prepare-only` 只拉取并验证两份源码，可在无 NPU 的机器上使用。两版完整源码由脚本从 GitCode 取回，GitHub 上保留测试代码和增量修复补丁。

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

已有两份正确的源码 checkout 时，可以直接执行 `build-and-run.sh BEFORE_SOURCE AFTER_SOURCE NEW_OUTPUT_DIR`。手动入口在运行前需要加载 CANN 环境。

## 验证与报告

开跑前读取两个 vendor 的设备元数据。修复版至少应包含一个已启用硬同步的 kernel，否则停止。

- MTP3 和 MTP7 采用相同的有序 TopK、冷启动和满缓存初态。CPU 参考检查每个 query 位置的槽号、缓存、LRU、miss 有效前缀和尾部、模式及 resident 页。计时前后还检查只读输入和保护区。
- 每个性能样本前恢复相同初态。只计精确匹配的目标 `SparseKvPlan` 设备 kernel Duration，检查样本数、Step Id 和 Block Num。
- 修复前记录可重现的旧错误状态。修复后覆盖拒绝后复用同一 workspace、请求变为不活跃及零有效行。
- 修复版运行 MTP7 超限输入及 4095、4096 条边界。另用两个独立 stream 和独立状态检查并发执行。
- 默认仅给修复版执行超限和多流工况。专用测试设备可设置 `PROBE_BEFORE=1` 重现旧版超限。旧版可能报设备错误或挂起，脚本保留日志，只有通过 CPU 门禁的工况才进入性能对照。
- `report.md` 为汇总，`before/` 和 `after/` 保留库及设备对象身份、日志、逐样本时长和 profiler CSV。源码构建模式下它们位于输出目录的 `results/`。
