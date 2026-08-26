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
