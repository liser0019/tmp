端侧 AI 的**观测数据很有价值**，但它被旧日志里的“TP-shared”误导了。最终方向接近，准确根因应该改写为：

> 旧补丁把实际 KV 池改成了“每个 TP rank 一套本地 mapped-host 池”，但 PD 拉取仍然沿用“所有 TP rank 共同填充一套共享池”的分片方式。于是每个本地池只收到一部分 Main KV；Attention 选到其他 rank 负责的 token 时，就会从未填充的位置加载数据。

这比“TP 共享偶尔失败”更准确。

旧补丁实际上同时存在两套互相矛盾的语义。

原代码仍然初始化：

```python
config.alloc_size = 384GB if tp_rank == 0 else 0
config.scene = offload.Scene.SHARED
```

所以日志仍然打印：

```text
78 TP-shared main layers
```

但补丁随后绕开了这个 MemFabric 共享池，改用：

```python
aclrtMallocHost
aclrtHostRegisterV2
aclrtHostGetDevicePointer
```

而且明确改成：

```python
if tp_rank == 0 or _WZJ_KV_OFFLOAD_MAPPED_HOST:
    # 每个 rank 都分配自己的 CPU KV
```

补丁还做了这些配套修改：

- 每个 TP rank 都有 `k_caches_cpu/v_caches_cpu`；
- mapped-host 模式不再广播 rank0地址；
- 每个 rank 使用自己的 `gvas_k_bases/gvas_v_bases`；
- 每个 rank 都写回自己新产生的 Decode KV；
- 非 rank0 的 `_cpu_cache_pair()` 也返回本地池。

这些改动可以在你原来的 [补丁文件](/home/welt/.codex/attachments/8c5e559a-02d5-41f1-8071-33f7605a041b/pasted-text.txt:1014) 中看到。

所以真实结构已经变成：

```text
TP rank 0 → 本地 Host Pool 0
TP rank 1 → 本地 Host Pool 1
TP rank 2 → 本地 Host Pool 2
TP rank 3 → 本地 Host Pool 3
```

“只有 rank0 分配384GB”的配置描述的是原来的 MemFabric SHARED 池，**不能说明 patched CPU KV 只有 rank0分配**。旧补丁实际让四个 rank 都另外分配了 mapped-host KV。

真正没有同步修改的是 D 侧拉取逻辑。它仍然执行：

```python
owned_start, owned_end = _tp_block_range(
    len(d_main_ids),
    self.tp_rank,
    state.tp_size,
)
```

见旧版 [read_thread.py](/home/welt/workspace/kvoffload/cpu_baseline/vllm_ascend_0723/vllm-ascend/vllm_ascend/distributed/kv_transfer/sfa_pd_cpu_offload/read_thread.py:466)。

这段代码原本适用于共享池：

```text
rank0 拉 block 0～24 ┐
rank1 拉 block 25～49│
rank2 拉 block 50～74├──共同填入同一套共享池
rank3 拉 block 75～99┘
```

可补丁把池改成本地独立池后，行为变成了：

```text
Pool 0：只有 block 0～24
Pool 1：只有 block 25～49
Pool 2：只有 block 50～74
Pool 3：只有 block 75～99
```

每个 NPU 的 Lightning Indexer/TopK 都可能选择任意历史 token。例如 rank1选到 block 10 时，它会从自己的 Pool 1读取，但 Pool 1的 block 10从未拉取，里面可能是 NaN、旧值或未初始化数据。

随后发生：

```text
错误 Host KV
→ sparse_copy 搬入 topk_buffer
→ Sparse Flash Attention 产生 NaN
→ 下一层 Query 也变成 NaN
→ 后续层全部雪崩
→ 输出连续 !!!
```

这也解释了为什么 TP=1 的5层版本不暴露问题：

```text
TP=1
→ 不存在分片
→ 唯一 rank 拉取全部 Main KV
→ 本地池完整
```

而 TP=4 会暴露：

```text
TP=4
→ 每个 rank 只拉约1/4
→ 但每个 rank 拥有独立池
→ 每个池都不完整
```

“某些层 finished read 4次，某些层1次”也不一定随机。`finished read` 只有当前 rank 获得非空传输描述符时才打印：

- 请求只有1个 Main block 时，`_tp_block_range()` 只会分给一个 rank，所以通常只打印1次；
- block 数量足够多时，四个 rank 都有分片，可能打印4次；
- 含 Indexer 的层每个 rank 还有本地 Indexer 目标，也更容易打印4次。

所以不能用 `78 + 21×4` 直接推导日志总数。日志次数受 block 数量、分片和 Indexer 是否存在共同影响。

还有一个检查口径需要注意：如果“97% NaN”是扫描完整的4096容量 resident buffer 得出的，它本身不一定说明错误，因为没有被使用的槽位可以保持未初始化。真正有决定性意义的是：

```text
current_slots 指向的槽位是否为 NaN
或者
本轮 miss_slots 写入后对应槽位是否为 NaN
```

如果探针检查的是这些真正被 SFA 引用的槽位，那么“topk_buffer 有效输入为 NaN”就是实锤；如果扫描的是完整4096槽，则97%这个比例需要谨慎解释。

端侧 AI 最后说“可能需要从 rank0广播给其他 rank”，方向上是为了让每个 rank得到完整数据，但不一定是最佳修法。旧补丁有两种理论修法：

1. 恢复真正的 TP共享池，然后继续让四个 rank分片拉取；
2. 保留每个 rank本地池，让每个 rank都拉取完整 Main KV。

我们新写的 A5版本选择的是第二种：

```text
A5 rank-local Host Pool
→ replicate_main_pool=True
→ 跳过 _tp_block_range 分片
→ 每个 Decode TP rank 拉取完整 Main KV
```

所以这次端侧结果反而进一步验证了我们新方案里“每个 A5 TP rank必须完整拉取 Main KV”的必要性。

端侧结论可以修正成一句更准确的话：

> `resident_seq_lens` 已修好；当前旧补丁把 A5 CPU KV改成了 per-rank mapped-host 池，却仍按 TP共享池方式分片拉取 Main KV，导致每个 rank的本地池不完整，TopK命中未填充 token 后将 NaN装入 resident buffer，最终造成 Attention雪崩。

我没有修改任何代码。
===
是的。这次修改解决了两类问题：把新的 NPU 版 Plan/Transfer 接入官方 1.2，以及缩短每层重复执行时的 Host 调用链。

官方 1.2 原本只有类似下面的能力：

```text
CPU 计算 LRU 和搬运方案
        ↓
生成 src/dst/len 搬运描述
        ↓
调用 sparse_copy
        ↓
NPU 按描述搬运 KV
```

官方 1.2 的 `sparse_copy` 包装本身很薄，但它要求 CPU 先准备完整的搬运清单。也就是说，LRU 查询、命中判断、槽位分配等工作主要在 CPU 基线里完成。

旧 SIMT 版本把这部分工作移到了 NPU：

```text
TopK 等输入
    ↓
Plan kernel：查缓存、更新 LRU、分配槽位
    ↓
Transfer kernel：搬运缺失的 KV
```

这个方向是对的，也是新 kernel 执行时间比较短的主要原因。不过，旧 SIMT 的调用方式还存在 Host 热路径开销。

每层调用大致需要：

```text
Python 检查十多个张量
→ 读取 shape/dtype/device/contiguous
→ 根据 shape 计算参数
→ 查询 workspace 大小
→ 提取十多个 data_ptr
→ 把二十多个参数传给 pybind
→ C++ 再检查和组织参数
→ 提交 Plan + Transfer
```

这些工作单次未必很慢，但 decode 的每一步、每一层都执行一次，就会积累起来。NPU kernel 优化得越快，Host 准备和提交所占的比例反而越明显。

我没有直接认定 profile 里的所有 Free 都来自 Python，因为设备也可能在等待其他 stream 或数据依赖。我的处理原则是：先删掉代码中可以确定为重复的 Host 工作，同时保持执行顺序和异步语义不变。

具体做了这些修改。

第一，把两个优化版 kernel 接入官方 1.2。

新的 Plan 使用哈希查找、并行扫描和 UB 临时空间完成命中查询、miss 压缩、槽位分配和 LRU 更新，避免一些重复遍历。新的 Transfer 会把所有 miss 更均匀地分配给不同核，并使用双缓冲分块搬运。

对应代码是：

- [Plan kernel](/home/welt/workspace/ana_simt_multibatch/official_mf/memfabric_hybrid-gitcode-release-1.2/src/acc_offload/csrc/operators/acc_offload_sparse_kv_plan_runtime.cpp)
- [Transfer kernel](/home/welt/workspace/ana_simt_multibatch/official_mf/memfabric_hybrid-gitcode-release-1.2/src/acc_offload/csrc/operators/acc_offload_sparse_kv_transfer_runtime.cpp)

Plan 和 Transfer 仍然是两个设备 kernel，因为 Transfer 必须使用 Plan 产生的结果。但在 Host 看来，它们由同一个框架回调连续提交到当前 NPU stream：

```text
一次 Python/pybind 调用
        ↓
一次 RunOpApiV2
        ↓
Plan kernel
        ↓
Transfer kernel
```

旧 SIMT 版本其实已经是这样，因此性能提升并不是从“两次 Python 调用变成一次”。主要收益来自新 kernel 和后面的 prepared 接口。

第二，把“首次检查”和“每层运行”拆开。

我增加了两种调用方式：

```python
# 普通接口：每次调用都检查
sparse_kv_load_runtime(...)

# 快速接口：初始化时检查一次
prepared = prepare_sparse_kv_load_runtime(...)

# 热路径中反复调用
prepared.run()
```

`prepare` 阶段完成：

- 检查张量类型、shape、device 和连续性；
- 提取所有张量地址；
- 确认 workspace；
- 整理 Plan/Transfer 的参数；
- 保存张量引用，避免底层内存提前释放。

此后张量里的内容可以改变，例如新的 TopK、请求 ID 和 LRU 状态，但张量的存储地址和形状保持不变。这样每层调用 `run()` 时就不需要重新读取十多个张量的元数据，也不需要重新提取地址和编组大量参数。

主要代码在：

- [Python prepared API](/home/welt/workspace/ana_simt_multibatch/official_mf/memfabric_hybrid-gitcode-release-1.2/src/smem/python/memfabric_hybrid/memfabric_hybrid/mf_sparse_kv_runtime.py)
- [pybind 封装](/home/welt/workspace/ana_simt_multibatch/official_mf/memfabric_hybrid-gitcode-release-1.2/src/acc_offload/csrc/python_wrapper/pymf_sparse_kv_runtime.cpp)
- [Host 实现](/home/welt/workspace/ana_simt_multibatch/official_mf/memfabric_hybrid-gitcode-release-1.2/src/acc_offload/csrc/acc_offload_sparse_kv_runtime.cpp)
- [公开接口](/home/welt/workspace/ana_simt_multibatch/official_mf/memfabric_hybrid-gitcode-release-1.2/src/acc_offload/include/host/acc_offload_sparse_kv_runtime.h)

预期的热路径因此从：

```text
Python 全量检查
→ workspace 查询
→ 提取全部地址
→ 参数编组
→ pybind
→ Plan
→ Transfer
```

缩短成：

```text
prepared.run()
→ 检查句柄是否有效
→ 获取当前 stream
→ Plan
→ Transfer
```

第三，复用了官方 1.2 的内存管理方式。

不能简单把普通 CPU 指针交给 NPU kernel。我增加了 Host 地址范围检查以及设备可访问地址转换，并记录内存池初始化代次。如果内存池被重新初始化，旧的 prepared 对象会拒绝运行，防止它继续使用已经失效的地址。

这部分主要保证正确性，但它也是“只绑定一次地址”的基础。

第四，隔离了 A5 kernel 的构建。

新的 Plan 使用混合 SIMD/SIMT 编译入口，因此通过 `bisheng -x asc` 单独生成静态库，再链接到官方扩展中：

- [构建配置](/home/welt/workspace/ana_simt_multibatch/official_mf/memfabric_hybrid-gitcode-release-1.2/src/acc_offload/csrc/operators/sparse_kv_runtime.cmake)

这主要解决兼容性，不会天然让运行变快，也不会改变 Plan/Transfer 的执行逻辑。

需要特别说明：prepared 接口已经在 MemFabric 库里实现，但当前看到的 vLLM manager 仍然调用普通的、每次检查的接口：

- [当前 manager 调用位置](/home/welt/workspace/ana_simt_multibatch/vllm-ascend-fit_a5_sparse_kv_load_runtime/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py:1462)

因此目前可以分成两部分看：

- 新 Plan/Transfer kernel 的设备端优化已经接入；
- prepared 带来的 Host 优化只有在 manager 创建并复用 prepared 对象后才会真正生效。

另外，上游的 `index_select`、`copy_`、TopK 整理等操作仍然存在；每层重新执行 Plan、ACLGraph 能否捕获，以及 `skip_topk` 的跨层复用也没有被这次修改解决。

所以这次工作的准确结论是：**库层已经提供更快的 NPU kernel 和低开销 Host 接口，但要获得完整的端到端收益，还需要把 vLLM manager 改为复用 prepared 对象，然后在 A5 上重新抓 profile，分别确认 Host gap、Plan/Transfer 时间和总体 attention 段时间。**


=================
==================
我对照了 CANN 官方文档和 GitCode 上当前的 `88408f64` 分支。结论分两种“入图”来看：

| “入图”的含义 | 当前实现 |
|---|---|
| 你链接里的 **GE/Ascend IR 算子入图** | **不支持** |
| vLLM 使用的 **ACLGraph/NPUGraph 捕获回放** | **kernel 具备捕获条件，但端到端尚未验证；PIECEWISE 下大概率仍在图外，FULL_DECODE_ONLY 下有机会捕获** |

### 1. 当前实现不是官方文档里的 GE 算子

你给的[算子入图开发文档](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/operator_graph_development/overview.md)描述的是 GE 图开发。它要求提供：

- 算子原型 `OpDef/OP_ADD`
- Host Tiling
- Shape 推导
- DataType 推导
- Kernel 实现
- 算子包和 GE 入图适配代码

当前 Sparse KV 实现只有：

```text
Python
  → pybind
  → RunOpApiV2
  → Plan kernel
  → Transfer kernel
```

两个 kernel 由 `bisheng -x asc` 编译成静态库：[sparse_kv_runtime.cmake](/home/welt/workspace/ana_simt_multibatch/official_mf/memfabric_hybrid-gitcode-release-1.2/src/acc_offload/csrc/operators/sparse_kv_runtime.cmake:4)

然后使用 `<<<...stream>>>` 直接发射：

- [Plan launch](/home/welt/workspace/ana_simt_multibatch/official_mf/memfabric_hybrid-gitcode-release-1.2/src/acc_offload/csrc/operators/acc_offload_sparse_kv_plan_runtime.cpp:546)
- [Transfer launch](/home/welt/workspace/ana_simt_multibatch/official_mf/memfabric_hybrid-gitcode-release-1.2/src/acc_offload/csrc/operators/acc_offload_sparse_kv_transfer_runtime.cpp:258)

仓库里没有找到 `OpDef`、`OP_ADD`、`InferShape`、`InferDataType` 或 Host Tiling 注册。因此 GE 不认识这是一个计算图节点，也不能对它做 GE 层面的融合、内存规划或图优化。

### 2. 但它有机会被 ACLGraph 捕获

ACLGraph 的要求宽松很多。CANN 会记录指定 stream 上提交的任务，后续通过 replay 一次性执行，从而减少 Host 下发开销。[CANN Capture API](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/runtimeapi/aclcppdevg_03_1782.html)

官方 TorchAir 文档明确说明，ACLGraph 的 `reduce-overhead` 模式：

> 不需要算子注册到 Ascend IR 计算图。

[官方 reduce-overhead 文档](https://www.hiascend.com/document/detail/zh/Pytorch/710/modthirdparty/torchairuseguide/torchair_00038.html)

当前代码具备几个有利条件：

- 获取当前 NPU stream：[acc_offload_operators_launch.cpp](/home/welt/workspace/ana_simt_multibatch/official_mf/memfabric_hybrid-gitcode-release-1.2/src/acc_offload/csrc/launch/acc_offload_operators_launch.cpp:75)
- Plan 和 Transfer 提交到同一个 stream。
- 两个 launch 都是异步的，没有读取 `miss_count` 回 Host，也没有 stream synchronize。
- 参数在回调中按值保存，避免捕获延迟执行时引用失效。
- 输入和 LRU 状态使用预分配的固定地址。
- 两个 kernel 合并在一次 `RunOpApiV2` 回调里：[acc_offload_operators_launch.cpp](/home/welt/workspace/ana_simt_multibatch/official_mf/memfabric_hybrid-gitcode-release-1.2/src/acc_offload/csrc/launch/acc_offload_operators_launch.cpp:77)

`RunOpApiV2` 本身会把回调放进 TorchNPU TaskQueue；官方扩展示例也推荐 `stream(false) + RunOpApiV2` 维持异步下发。[TorchNPU 实现](https://gitee.com/ascend/pytorch/blob/master/torch_npu/csrc/framework/OpCommand.cpp)、[官方扩展示例](https://gitcode.com/Ascend/op-plugin/blob/master/examples/cpp_extension/README.md)

因此，从 kernel launch 这一层看，**Plan 和 Transfer 没有明显的 ACLGraph 硬性障碍**。

### 3. 是否真正进入 vLLM 的图，取决于图模式

你们当前 vLLM‑Ascend 在 PIECEWISE 模式下，把下面两个算子设置为切图点：

```python
"vllm::mla_forward",
"vllm::dsa_forward",
```

见 [platform.py](/home/welt/workspace/ana_simt_multibatch/vllm-ascend-fit_a5_sparse_kv_load_runtime/vllm_ascend/platform.py:571)。

Sparse KV 调用发生在 `mla_forward` 内。因此：

```text
PIECEWISE：
图内片段 → mla_forward 图外执行 → 图内片段
                    ↓
              Plan + Transfer
```

这种情况下，即便 Plan/Transfer 自身可以被 ACLGraph 捕获，它们也没有处于当前 piece 的捕获范围内，仍会每层经过 Python、pybind 和 `RunOpApiV2` 下发。

进入 FULL/FULL_DECODE_ONLY 分支时，代码会清空 `splitting_ops`：[platform.py](/home/welt/workspace/ana_simt_multibatch/vllm-ascend-fit_a5_sparse_kv_load_runtime/vllm_ascend/platform.py:581)。这样整个 decode forward 有机会一起被 `torch.npu.NPUGraph` 捕获，Plan 和 Transfer 才可能随图 replay。

所以：

- 实际日志显示 `PIECEWISE`：当前 Sparse KV 链基本仍在图外。
- 实际日志显示 `FULL_DECODE_ONLY`，且 decode 桶命中：理论上可以捕获。
- 日志出现 `Replaying aclgraph`，只能证明某张图在 replay，不能单独证明 Plan/Transfer 已经在图内。

### 4. 当前代码还有两个实际缺口

第一，GitCode 分支自己的文档已经写明，尚未在 NPU 上验证完整 graph capture/replay：[sparse_kv_runtime.md](/home/welt/workspace/ana_simt_multibatch/official_mf/memfabric_hybrid-gitcode-release-1.2/docs/sparse_kv_runtime.md:172)。所以目前只能评价为“结构上可捕获”，不能评价为“已经支持并验证”。

第二，当前 vLLM manager 仍调用完整检查接口：

```python
offload.sparse_kv_load_runtime(...)
```

见 [sparse_kv_offload_manager.py](/home/welt/workspace/ana_simt_multibatch/vllm-ascend-fit_a5_sparse_kv_load_runtime/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py:1462)。

它没有使用 MemFabric 新增的：

```python
prepare_sparse_kv_load_runtime(...)
prepared.run()
```

因此只要 attention 仍在图外，每层 Python 校验、地址提取和 pybind 调用仍会发生，新写的低 Host 开销接口尚未真正接到模型热路径。

此外，这两个本地版本目前还有接口版本漂移：vLLM 在调用中额外传入了 `num_physical_blocks`，[manager 第1483行](/home/welt/workspace/ana_simt_multibatch/vllm-ascend-fit_a5_sparse_kv_load_runtime/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py:1483)，而 GitCode 分支当前 Python API 没有这个参数：[mf_sparse_kv_runtime.py](/home/welt/workspace/ana_simt_multibatch/official_mf/memfabric_hybrid-gitcode-release-1.2/src/smem/python/memfabric_hybrid/memfabric_hybrid/mf_sparse_kv_runtime.py:110)。如果服务器正好组合使用这两个版本，会先发生参数数量不匹配，根本到不了 kernel 捕获阶段。

最合适的路线是：先统一这处 API，随后做一个独立的 `torch.npu.NPUGraph` 测试，把 `prepared.run()` 放进 capture，连续 replay 并与 eager 结果比较。该测试通过后，再验证 `FULL_DECODE_ONLY` 下 Plan/Transfer 是否随整图回放。现阶段没有必要先把它完全重写成 GE 算子。

====================
==================
这份排查抓住了“自定义 Sparse KV 链在 PIECEWISE 图外逐层执行”这个核心问题，但有两处结论说得过满。我的判断是：

| 结论 | 评价 |
|---|---|
| vLLM 图配置已经开启 | 基本正确 |
| 整个运行全程没有 replay | 有较强迹象，但要满足日志完整等前提 |
| profiler 采集会强制该 iteration eager | **不正确，混淆了两种 profile** |
| Sparse KV manager/pybind 链位于 PIECEWISE 图外 | 基本正确 |
| 它把整个模型主体都踢出了图 | **证据不足，也不符合 PIECEWISE 的设计** |
| `[1,2]` 可能没有命中实际 batch | 很值得优先排查 |

### 1. 图开关正确，不代表每次请求都会走图

当前配置允许使用 PIECEWISE，但每次实际执行时还会调用 dispatcher。dispatcher 可以根据 token 数、batch descriptor 等条件返回 `CUDAGraphMode.NONE`：

[model_runner_v1.py:3050](</home/welt/workspace/ana_simt_multibatch/vllm-ascend-fit_a5_sparse_kv_load_runtime/vllm_ascend/worker/model_runner_v1.py:3050>)

```python
if force_eager:
    return CUDAGraphMode.NONE

return self.cudagraph_dispatcher.dispatch(...)
```

因此：

```text
配置 cudagraph_mode=PIECEWISE
             ≠
每个运行批次实际 runtime_mode=PIECEWISE
```

`VLLM_USE_BREAKABLE_CUDAGRAPH=False` 确实只关闭 DeepSeek V4 的 breakable graph，不会关闭普通 PIECEWISE：

[platform.py:57](</home/welt/workspace/ana_simt_multibatch/vllm-ascend-fit_a5_sparse_kv_load_runtime/vllm_ascend/platform.py:57>)

这部分小模型判断正确。

### 2. “Replaying aclgraph 0次”是强证据，但有前提

当前 vllm-ascend 的逻辑是：

- runtime mode 不匹配时直接 eager 执行；
-第一次遇到 batch descriptor 时 capture；
-再次遇到同一个 descriptor 时打印 `Replaying aclgraph` 并 replay。

对应代码在：

[acl_graph.py:133](</home/welt/workspace/ana_simt_multibatch/vllm-ascend-fit_a5_sparse_kv_load_runtime/vllm_ascend/compilation/acl_graph.py:133>)  
[acl_graph.py:252](</home/welt/workspace/ana_simt_multibatch/vllm-ascend-fit_a5_sparse_kv_load_runtime/vllm_ascend/compilation/acl_graph.py:252>)

所以，如果满足以下条件：

- 日志来自正确的 D worker 进程；
- INFO 日志没有被过滤；
- 服务完整运行了多次相同 batch；
- 服务器安装的源码与检查的版本一致；

那么 `Replaying aclgraph` 为0次，确实强烈说明没有 replay。

但报告又说 run13/run14 没有完成一次稳定、重复的真实推理。如果每个 batch descriptor 只走了第一次 capture，或者请求在第二次命中之前失败，那么0次 replay 也可能是正常结果。因此现在还不能写成“全程确定 eager”。

另外，`trace_view.json` 中搜索不到字符串 `graph` 的证明力较弱。Profiler 里的 graph launch 不一定包含直观的 `graph` 名称。

### 3. “性能采集 iteration 被强制 eager”这一条是错误的

报告引用的代码确实存在：

[model_runner_v1.py:3568](</home/welt/workspace/ana_simt_multibatch/vllm-ascend-fit_a5_sparse_kv_load_runtime/vllm_ascend/worker/model_runner_v1.py:3568>)

```python
force_eager=is_profile or ...
```

但它位于 `_dummy_run()` 中。这里的 `is_profile` 指的是启动阶段为了估算显存、初始化模型所做的 `profile_run`，不是后来对真实请求启动 torch_npu/MindSpore profiler。

实际的性能采集只是启动 profiler，然后正常调用 `execute_model`：

[worker.py:682](</home/welt/workspace/ana_simt_multibatch/vllm-ascend-fit_a5_sparse_kv_load_runtime/vllm_ascend/worker/worker.py:682>)  
[worker.py:1018](</home/welt/workspace/ana_simt_multibatch/vllm-ascend-fit_a5_sparse_kv_load_runtime/vllm_ascend/worker/worker.py:1018>)

这里没有把运行模式改成 eager。

所以应当删除这条结论：

> “想抓到入图 profile 与当前 vllm-ascend 实现冲突。”

正常情况下，性能 profiler 可以采到 graph replay；它可能影响时序，但不会因为这段 `is_profile` 代码自动关闭图。

### 4. Sparse KV 链位于 PIECEWISE 图外，这部分判断基本正确

PIECEWISE 会把 `vllm::dsa_forward` 作为 splitting op：

[platform.py:561](</home/welt/workspace/ana_simt_multibatch/vllm-ascend-fit_a5_sparse_kv_load_runtime/vllm_ascend/platform.py:561>)

SFA offload manager 位于 Attention 调用内部，因此下面这些工作很可能每层都在图外执行：

```text
Python整理TopK
→ manager校验
→ staging copy
→ pybind
→ RunOpApiV2
→ Plan
→ Transfer
→ SFA
```

这可以解释为什么，即使周围的矩阵计算已经 replay，Sparse KV 这一段仍存在逐层 Host 下发。

但是，PIECEWISE 的目的就是：

```text
图内子图 → Attention图外段 → 图内子图 → Attention图外段
```

源码甚至明确说明 PIECEWISE 大约每层捕获一个子图：

[acl_graph.py:167](</home/welt/workspace/ana_simt_multibatch/vllm-ascend-fit_a5_sparse_kv_load_runtime/vllm_ascend/compilation/acl_graph.py:167>)

因此，自定义 Sparse KV 链在图外，**不会自动导致所有图内子图都无法建立**。报告中“把模型主体踢出了图”的说法没有足够证据。

### 5. 0.08ms kernel、2.6ms间隔，不能直接全部算成 Host 空隙

两次 SFA 之间还可能包含：

- 当前层剩余计算；
- 下一层 Lightning Indexer；
- 其他 stream 上的算子；
- stream 同步和依赖等待；
- Sparse KV 的 staging 操作；
- Host 下发时间。

所以：

```text
2.6ms 间隔 - 0.08ms SFA
```

不能直接等于2.52ms Host 开销。

只有同时看到以下证据，才能定性为 Host 下发空隙：

1. 这段时间所有 NPU stream 基本都没有有效任务；
2. CPU 线程正在执行 manager、pybind 或 `RunOpApiV2`；
3. CPU 调用结束后紧接着出现对应的 NPU Enqueue；
4. 没有等待通信、event 或其他 stream 依赖。

同样，单独看到 `Enqueue/Dequeue` 成对出现也不够。图回放后，Profiler 仍可能展开内部设备任务。应当检查 CPU 侧是否有同数量的 `acc_offload_sparse_kv_load_runtime`/`RunOpApiV2` 调用与之对应。

### 6. `[1,2]` 是现在最值得检查的因素

运行时 dispatcher 使用的是实际或 padding 后的 `num_tokens`，不一定等于请求数量。

例如：

- 普通 decode：2个请求可能是2个 token；
- speculative/MTP：1个请求可能包含多个 decode token；
- 并发请求超过2时，`num_tokens` 也可能超过2。

如果 capture sizes 只有 `[1,2]`，而实际稳态 decode 的 `num_tokens > 2`，dispatcher 很可能直接返回 `NONE`。这可以解释为什么配置显示 PIECEWISE，实际却从不 replay。

### 建议的最小验证

建议把下面设置临时加入下一次诊断运行，并确保在启动 vLLM 进程前生效：

```bash
export VLLM_LOGGING_LEVEL=DEBUG
```

对于 PIECEWISE，只有第一个 partition 默认打印 capture 日志，这是有意减少日志量；官方 vLLM 0.25.1 的 wrapper 也采用相同的按 batch descriptor capture/replay机制。[vLLM 0.25.1源码](https://raw.githubusercontent.com/vllm-project/vllm/v0.25.1/vllm/compilation/cuda_graph.py)

同时开启 `cudagraph_metrics`。它会记录：

- unpadded tokens；
- padded tokens；
- runtime mode；
- 每种模式出现次数。

这些正是官方指标提供的内容。[vLLM observability说明](https://docs.vllm.ai/en/stable/api/vllm/config/observability/)

然后先不要开启性能 profiler，发一个持续生成足够多 token 的单请求，观察：

1. 是否出现 `Capturing a aclgraph`；
2. 后续是否出现 `Replaying aclgraph`；
3. metrics 中 runtime mode 是 `PIECEWISE` 还是 `NONE`；
4. 实际 padded/unpadded token 是否超过 `[1,2]`。

判断关系如下：

| 结果 | 含义 |
|---|---|
| 一直 `NONE` | dispatcher/桶没有命中 |
| 有 capture，无 replay | descriptor一直变化、运行次数不足或缓存被清理 |
| 有 PIECEWISE replay，但 Sparse KV 仍逐层下发 | 周围子图已入图，Attention/Sparse KV 仍在图外 |
| 没有 capture 日志且 metrics 为 PIECEWISE | 再检查日志进程、debug设置和 wrapper 是否实际使用 |

我目前更倾向于：**PIECEWISE 周围子图可能因 `[1,2]` 没命中而没有 replay；Sparse KV manager 链本身则确定仍在 Attention 图外逐层执行。** 这两个问题可以同时存在，但不能把后者直接当成前者的唯一原因。


=======
# tmp
在。我的评估是：这份结论总体正确，当前确实应该暂停 PD E2E，先解决 D 侧 Host DRAM pool 初始化。但“根因已经完全确定为新代码跳过 Export/Import”这句话需要修正。

结论

   判断                                结论
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   MemFabric 构建与安装                ✅ 已通过，之前 Mixed Plan 编译问题已解决
  ──────────────────────────────────  ─────────────────────────────────────────────────────────
   DEVICE_URMA Python API              ✅ 已确认
  ──────────────────────────────────  ─────────────────────────────────────────────────────────
   Native Runtime                      ❌ 阻塞在 kernel 之前的 Host DRAM 映射
  ──────────────────────────────────  ─────────────────────────────────────────────────────────
   D 进程                              ❌ 确定会经过同一初始化路径，大概率同样失败
  ──────────────────────────────────  ─────────────────────────────────────────────────────────
   P 进程                              🟡 不经过 Sparse KV Host pool，但仍需验证大块 HBM 注册
  ──────────────────────────────────  ─────────────────────────────────────────────────────────
   PD E2E                              ❌ 现在继续没有意义
  ──────────────────────────────────  ─────────────────────────────────────────────────────────
   问题性质                            release/1.2 与当前 A5 HDK/driver 的 Host 映射兼容性问题
  ──────────────────────────────────  ─────────────────────────────────────────────────────────
   是否是 Runtime Plan/Transfer bug    ❌ 目前还没执行到这两个 kernel

1. D 侧前置阻塞判断是正确的

  D 侧 manager 明确执行：

  config.scene = offload.Scene.SHARED
  config.register_host_memory = True
  offload.initialize(config)

  对应源码：

  /home/welt/workspace/ana_simt_multibatch/vllm-ascend-fit_a5_sparse_kv_load_runtime/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py:396

  因此 Native 测试里的：

  HalMemSetAccess failed: 65534
  → offload.initialize failed

  不是孤立测试问题。D 进程初始化 CPU KV pool 时确实会经过同一路径。

  所以当前判断：

  Native Runtime FAIL
  → D 无法初始化 Host KV pool
  → PD E2E 无法继续

  是成立的。

2. 反馈里的根因描述有一处不准确

  新 release/1.2 当前路径是：

  HalMemCreate
  → HalMemMap
  → HalMemSetAccess
  → ExportInner

  对应：

  /home/welt/workspace/ana_simt_multibatch/memfabric_hybrid/src/hybm/csrc/mm/hybm_vmm_based_segment.cpp:334

  但它并没有完全跳过 ExportInner，而是把 ExportInner 移到了 HalMemSetAccess 后面。

  旧 19dfd500 路径本身也调用了 HalMemSetAccess，顺序是：

  ExportInner
  → HalMemMap
  → HalMemSetAccess

  而且在 DRAM_MAP_HOST_VA 置位时，旧路径同样不会走 HalMemImport。

  因此更准确的根因是：

  > release/1.2 最近调整了 Host DRAM 映射、授权与导出的调用顺序；该顺序在当前服务器的 A5 driver/HDK 组合上执行 HalMemSetAccess 返回 65534。旧调用顺序在相同硬件上曾成功，说明存在明显的版本兼
  > 容性回归。

  release/1.2 中引入该顺序的提交说明，正是为了适配另一个 HDK 行为变化。这反而提示我们：

  release/1.2 预期的 HDK 行为
  ≠
  当前服务器 driver/HDK 的实际行为

  所以不宜绝对说“不是环境问题”。更准确是：

  MemFabric release/1.2 代码
  ×
  当前 A5 driver/HDK
  配套不兼容

  此外，官方 release/1.2 的公开硬件矩阵主要列出 A2/A3，并未把 A5 列为正式支持平台，因此我们当前属于实验适配范围。MemFabric release/1.2
  (https://gitcode.com/Ascend/memfabric_hybrid/tree/release/1.2)

3. 这不是最近 70c9aff9 引入的

  70c9aff9 只修改了：

  AccOffload kernel 安装编译方式
  AIV/Mixed device library 拆分
  相关测试与 README

  没有修改：

  hybm_vmm_based_segment.cpp
  HalMemMap
  HalMemSetAccess
  Host DRAM allocation

  因此当前初始化失败不是上一轮 Mixed Plan 构建修复造成的，而是构建成功后暴露出的下一个 release/1.2/A5 兼容问题。

4. P 侧评估需要稍微保守一点

  P 侧确实被要求关闭 Sparse KV offload：

  /home/welt/workspace/ana_simt_multibatch/vllm-ascend-fit_a5_sparse_kv_load_runtime/vllm_ascend/distributed/kv_transfer/sfa_pd_cpu_offload/connector.py:77

  所以 P 不会初始化 D 侧的 Host DRAM pool。

  但 P 后续仍会注册实际 paged KV Cache：

  /home/welt/workspace/ana_simt_multibatch/vllm-ascend-fit_a5_sparse_kv_load_runtime/vllm_ascend/distributed/kv_transfer/sfa_pd_cpu_offload/worker.py:661

  因此：

  P 不会遇到当前 HalMemSetAccess Host-pool 问题

  不等于：

  P 一定可以完整启动

  P 仍可能卡在之前发现过的约 1.98 GiB HBM KV region 注册。建议把它作为独立验证项。

5. 下一步最有效的验证

  建议暂时不启动完整 PD，而是在同一容器、同一张卡、同一 driver 下做以下 A/B：

1. 新版 70c9aff9：复现当前失败。
2. 旧版 19dfd500：用完全相同的 Python 配置确认成功。
3. release/1.2 临时恢复旧调用顺序：
  
  ExportInner
  → HalMemMap
  → HalMemSetAccess
  
4. 再运行 Native Runtime 测试。
  
  如果第 3 项通过，基本就能确认：
  
  调用顺序/HDK 配套
  
  是直接原因。
  
  建议先做显式兼容开关，不要立刻做自动失败重试。因为当前代码在：
  
  HalMemMap 已成功
  HalMemSetAccess 失败
  
  后直接释放 handle，回滚过程并不明显完整；在同一进程原地重试可能留下 VA/映射状态。每个 A/B case 最好用全新 Python 进程。
  
6. 不建议采用的绕过方式

  不要通过下面方式“跑过去”：

- 关闭 register_host_memory
- 把 DVA 换回普通 CPU VA
- 跳过 HalMemSetAccess
- 在 Runtime 算子内部同步
- 直接继续启动 D 并等待后续报错
  
  因为 Runtime Transfer 的 DataCopyPad 最终必须能够从 NPU 访问 Host pool。初始化勉强返回成功但没有建立合法 DVA，只会把问题变成更危险的 AIV/MTE device fault。
  
最终定性

  当前最准确的状态是：

  > MemFabric release/1.2 的 Runtime kernel 已经成功构建安装，DEVICE_URMA API 也已导出；但 D 侧 registered Host DRAM pool 在当前 A5 driver/HDK 上执行 HalMemSetAccess 失败。该问题位于 Runtime
  > kernel 和 PD 传输之前，是 D 进程与 PD E2E 的确定前置阻塞。旧分支成功说明存在兼容性回归，但具体差异是 Host 映射/授权/导出顺序，而不是简单“新版本跳过了 ExportInner”。

  建议下一步优先做“release/1.2 旧顺序兼容实验”。一旦 Native Runtime 初始化和同步后的结果校验通过，再继续 P 侧大 HBM 注册和 PD E2E。
  ======================
  • 这份反馈已经把问题明显推进了一步。我的结论是：

  > Case F 对 HalMemSetAccess(65534) 的直接根因定位基本成立；但 Case G 得出的“ConnBased 无法提
  > 供 DVA、不能满足 PD”这一结论与 release/1.2 源码不一致，需要撤回并用干净构建重新验证。

  ## 1. Case F 的定位成立

  新旧版本的关键行为差异确实是：

  旧版本 A5 DRAM
  → HybmConnBasedSegment

  release/1.2 A5 DRAM
  → HybmVmmBasedSegment
  → HalMemSetAccess
  → DRV_ERROR_NOT_SUPPORT

  因此当前 offload.initialize() 失败的直接原因不是：

  - Runtime Plan/Transfer 算子；
  - config-store 端口；
  - UNRESTRICTED_MEM；
  - ExportInner 调用顺序；
  - SoC 识别错误。

  而是：

  > release/1.2 把 A5 Host DRAM 路由到了 VMM 路径，但当前服务器 driver/HDK 不支持该路径要求的
  > HalMemSetAccess(MEM_DDR_TYPE, MEM_DEV_SIDE)。

  不过建议把“70c9aff9 引入的回归”改成更准确的表述：

  > 相对旧版本而言，这是 release/1.2 上游 A5 DRAM 路由变化带来的兼容性回归；70c9aff9 是当前复
  > 现该问题的集成版本，不一定是最初引入路由变化的 commit。

  ## 2. Case G 的结论需要重新验证

  报告中写道：

  ConnBased 只使用 mmap
  不注册 Host memory
  get_device_address 返回 0
  因此无法满足 Device 访问 Host DRAM

  但 release/1.2 的 HybmConnBasedSegment 源码并不是这样。

  当设置：

  HYBM_FLAG_HOST_REGISTER_FOR_DEVICE

  或者使用 DEVICE_URMA/RDMA 等 device 数据面时，ConnBased 的 MapSlice() 会调用：

  HalHostRegister(
      mapped,
      size,
      HOST_MEM_MAP_DEV,
      logicDeviceId_,
      &dva);

  成功后还会把：

  GVA
  DVA
  HVA

  一起写入 HybmVaManager。

  而当前 AccOffload 配置：

  register_host_memory=True

  正会设置 HYBM_FLAG_HOST_REGISTER_FOR_DEVICE。Case E 打印的：

  flags=0x600

  也已经证明该 flag 存在。

  所以 ConnBased 的实际预期路径应该是：

  Host DRAM allocation/mmap
          ↓
  HalHostRegister
          ↓
  获得 NPU-visible DVA
          ↓
  AddVaInfo(GVA, DVA, HVA)
          ↓
  get_device_address(host_tensor)

  因此，ConnBased 不只是“绕过初始化”的路径，它本身就包含 Host memory device registration 能
  力。

  ## 3. “DVA=0 后 kernel 访问 0 地址”也存在证据矛盾

  当前 Python wrapper 对零 DVA 有 fail-fast：

  address = get_device_address_impl(...)
  if address == 0:
      raise RuntimeError(...)

  理论上如果 Case G 中：

  get_device_address(host_k) == 0

  程序应当在 Python 层抛出明确的 RuntimeError，而不是继续提交 Runtime kernel 后直接 exit 139。

  因此 Case G 更可能是以下几种情况之一：

  1. 安装环境混入了旧 Python wrapper；
  2. DVA 不是 0，而是非零但对 AIV/MTE 不可访问；
  3. 手工复制 .so 后，Python、core library 和 kernel library 版本不一致；
  4. exit 139 来自另一条异步 NPU 路径；
  5. 实际使用的 memfabric_hybrid 并非刚构建的包。

  Case G 使用了：

  ninja 增量构建
  → 手工复制 libmf_hybm_core.so
  → pip force-reinstall

  这可以用于快速诊断，但不足以形成最终结论。

  ## 4. 下一步最有判定力的测试

  不要马上继续跑完整 PD。建议回到干净 70c9aff9，只保留一个变量：

  让 A5 AccOffload Host DRAM 走 ConnBased

  保留原有：

  UNRESTRICTED_MEM
  HOST_REGISTER_FOR_DEVICE

  删除 Case C/D/E 的临时顺序调整和 fprintf，然后：

  rm -rf build output
  → 完整 build
  → 生成 run/wheel
  → 干净安装

  不要再手工复制单个 .so。

  之后按三层验证。

  ### A. Host pool 初始化

  验证：

  offload.initialize(config)

  必须返回成功。

  ### B. Host registration 与 DVA

  显式打印并检查：

  host_ptr = host_tensor.data_ptr()
  host_dva = int(offload.get_device_address(host_tensor))

  assert host_ptr != 0
  assert host_dva != 0

  同时临时记录 ConnBased 中：

  HalHostRegister ret
  HVA
  DVA
  GVA
  size
  AddVaInfo 参数
  TransformVa 返回值

  ### C. 最小 Device→Host-DVA 访问

  不要一开始运行复杂 Runtime test。先做很小的数据面测试：

  几 KB registered Host buffer
          ↑
  AIV/DataCopyPad
          ↑
  NPU tensor

  执行后：

  torch.npu.synchronize()

  再比较结果。

  判定关系如下：

   结果                                  结论
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   HalHostRegister 失败                  当前 driver 连 ConnBased Host registration 也不支持
  ────────────────────────────────────  ──────────────────────────────────────────────────────
   registration 成功，但 DVA=0           VA mapping/TransformVa 有 bug
  ────────────────────────────────────  ──────────────────────────────────────────────────────
   DVA 非零，但最小 DataCopyPad fault    当前 driver 的 registered Host DVA 不能被 AIV/MTE 使
                                         用
  ────────────────────────────────────  ──────────────────────────────────────────────────────
   最小 DataCopyPad 正确                 ConnBased 是可行兼容路径，可继续 Runtime 与 PD

  ## 5. 当前阶段的准确结论

  目前可以确认：

  MemFabric build/install                         PASS
  DEVICE_URMA Python API                         PASS
  A5 VMM Host DRAM initialization                FAIL
  失败原因                                       HalMemSetAccess unsupported
  Runtime Plan/Transfer kernel                   尚未执行
  PD Decode worker                               被前置初始化阻塞

  但暂时不能确认：

  A5 ConnBased registered Host DVA 不可用

  因为源码明确存在 HalHostRegister 路径，而 Case G 没有提供：

  HalHostRegister ret
  实际 DVA 数值
  Python wrapper来源
  进程实际加载的 native .so

  这些关键证据。

  ## 建议更新阶段记录

  建议把原来的：

  > ConnBased 不满足 PD 功能需求，真正需要 driver 支持 HalMemSetAccess。

  改成：

  > VmmBased 路径已确定被当前 driver 的 HalMemSetAccess 阻塞。ConnBased 初始化可以成功，且
  > release/1.2 源码包含 HalHostRegister 注册 Host memory 并生成 DVA 的能力；但 Case G 使用了
  > 增量构建和手工替换动态库，尚未可靠确认实际 DVA、加载库版本及最小 AIV Host-DVA 访问结果。下
  > 一步需要通过干净构建验证 ConnBased → HalHostRegister → nonzero DVA → minimal DataCopyPad，
  > 再判断 ConnBased 是否可以作为 A5 兼容方案。

  所以现阶段不必立刻找 driver 团队要求支持 HalMemSetAccess。先把 ConnBased 的 HalHostRegister
  路径做完上述最小闭环验证，它很可能正是当前最值得尝试的兼容路线。

─ Worked for 2m 59s ────────────────────────────────────────────────────────────
