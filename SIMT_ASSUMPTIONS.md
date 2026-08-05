# SIMT assumptions and server confirmations

No item in this document has been verified by an Ascend 950 compilation or device run.

## A1: CANN exposes the migration-skill SIMT wrappers

- **Assumption**: CANN 9.1 `kernel_operator.h` exposes `Simt::VF_CALL`, `Simt::Dim3`,
  `Simt::GetThreadIdx`, `Simt::GetThreadNum`, `__simt_vf__`, and `LAUNCH_BOUND`.
- **Basis**: A5 migration skill L3 guide.
- **Risk**: the supplemental official documents use `asc_vf_call`, `dim3`, and `threadIdx.x`
  instead of the wrapper spelling.
- **Server validation**: search the active CANN includes and compile only the two new TUs.
- **If false**: mechanically translate to the official C API spellings found in that installation;
  do not change the algorithms.

## A2: `VF_CALL` phase ordering and DSB spelling

- **Assumption**: CANN 9.1 accepts `asc_sync_data_barrier(mem_dsb_t::DSB_ALL)` in the outer AIV
  immediately after `Simt::VF_CALL`.
- **Basis**: the mixed-programming reference says VFs execute serially and completed results are
  written to UB/GM; its gather-to-UB example immediately consumes one VF's UB output in the next
  VF. The local `asc_sync_data_barrier` reference defines DSB_ALL as waiting for all earlier memory
  accesses. The implementation now uses both guarantees.
- **Risk**: wrapper `VF_CALL` and C API DSB spellings may not compose in the installed headers.
- **Server validation**: compile the two TUs, inspect generated diagnostics, and run 1000-loop
  deterministic tests.
- **If false**: use the exact `asc_vf_call`/fence spelling from the installed CANN examples without
  changing stage ownership.

## A3: `TBuf::GetPhyAddr()` can be passed as `__local_mem__`

- **Assumption**: casting a LocalTensor physical address to `__local_mem__ T*` is supported.
- **Basis**: migration skill `__local_mem__` example.
- **Risk**: the installed CANN may require `__ubuf__` rather than the wrapper spelling.
- **Server validation**: compile errors will identify the accepted address-space qualifier.
- **If false**: replace only the qualifier/cast spelling with the installed documented equivalent.

## A4: SIMT DCache has at least 40 KiB reserved

- **Assumption**: the raw bisheng build reserves the migration skill's required 40960 bytes while
  leaving enough UB for the existing dynamic TBuf allocations.
- **Basis**: A5 migration skill UB/DCache section.
- **Risk**: this project has no normal operator tiling layer and launches with a null second launch
  parameter. UB/DCache overlap can compile and then fail at runtime.
- **Server validation**: inspect compiler UB allocation output and run maximum supported shapes.
- **If false**: add the raw-kernel-specific dynamic UB/DCache launch configuration documented by
  the installed CANN, or reduce/reuse UB buffers. Do not guess a launch argument.

## A5: persistent LRU slot invariant

- **Assumption**: each row's `lru_slots` is a slot permutation.
- **Basis**: scalar algorithm and final LRU construction.
- **Risk**: duplicate slot indices can cause concurrent writes. Duplicate resident tokens are
  supported: classification deterministically selects the last matching LRU occurrence, matching
  scalar loop order.
- **Server validation**: add debug-only CPU assertions to the A/B harness before kernel launch.
- **If false**: define the desired corrupted-slot recovery semantics before changing the kernel.

## A6: Host validation covers scalar dimensions, not device-buffer contents

- **Assumption**: the conservative 216 KiB usable-UB budget matches the active raw-kernel launch.
- **Basis**: the Host side now checks int32 conversions, int64 index products, worst-case descriptor
  count, known address ranges, and aligned UB allocation bytes. The skill reserves 40 KiB of the
  256 KiB UB/DCache resource.
- **Risk**: the raw launch may reserve a different DCache amount. Host code cannot inspect NPU
  `miss_count` or `block_table` values without synchronization, so compat requires
  `0 <= miss_count[r] <= topk` and address safety still assumes valid block-table contents.
- **Server validation**: record production maxima, compiler UB allocation, and assert device input
  invariants in the test harness.
- **If false**: adjust the validated budget to the documented launch configuration or implement
  chunking; do not remove overflow checks.

## A7: runtime integer division/modulo in a SIMT VF

- **Assumption**: dav-c310 bisheng accepts signed positive `/` and `%` for runtime `block_size`.
- **Basis**: the scalar kernel already uses these operators, but not inside a SIMT VF.
- **Risk**: compile failure or slow software division. The skill recommends `Simt::UintDiv` with
  precomputed magic values, which this ABI does not provide.
- **Server validation**: compile and profile `compute_lru_resident_addrs` across block sizes.
- **If false**: compute documented magic/shift values in the Host wrapper and pass them as internal
  kernel parameters without changing the public C ABI.

## A8: current build flag and kernel-end DCCI behavior

- **Assumption**: `--cce-aicore-arch=dav-c310` enables the SIMT language extensions.
- **Basis**: current package build and migration skill.
- **Risk**: the installed compiler may require an additional SIMT option.
- **Server validation**: compile first without adding an unverified flag; inspect the first concrete
  compiler error.
- **If false**: add only the flag spelling and semantics confirmed by installed documentation.
  Do not add `-cce-aicore-dcci-before-kernel-end=false` blindly: the implementation has persistent
  GM state and explicitly depends on writeback.

## A9: compat and strict semantics are separate

- **Assumption**: default side-by-side and default-switch paths must first match Scalar behavior;
  corrected semantics remain opt-in.
- **Basis**: review decision.
- **Risk**: compat raw-count emission is unsafe if a device `miss_count` exceeds `topk`, just like the
  scalar code; the Host cannot validate values stored in device memory.
- **Server validation**: compare Scalar with `*_simt` under asserted valid production invariants;
  compare `*_simt_strict` with the corrected CPU oracle for duplicate/count-overflow cases.
- **If false**: choose one production semantic only after separate A/B evidence.

## A10: explicit SIMT DCache clean/invalidate

- **Assumption**: exit `DSB_ALL` + `asc_dcci_entire_all()` publishes dirty SIMT GM stores and
  invalidates retained lines on Ascend950PR dav-c310.
- **Basis**: the local cache-control reference lists 950 support and says DCCI refreshes Cache for
  both externally modified reads and immediate Scalar GM writeout. The mixed-programming guide
  identifies DCache as the SIMT path to GM. Entry `asc_dci()` is deliberately not used because its
  reference says dirty data is discarded without writeback.
- **Risk**: the exact difference between `entire_all` and `entire_out`, and whether an extra fence is
  required for SIMT stores, is not fully specified in the local excerpt.
- **Server validation**: inspect the active `kernel_operator.h` and installed 950 examples, compile,
  then run persistent-workspace and descriptor-kernel → Copy-kernel tests with sentinels.
- **If false**: use the officially documented clean+invalidate sequence, or convert persistent
  outputs to SIMT-to-UB plus AIV `DataCopyPad`. Never substitute `PipeBarrier<PIPE_ALL>` alone.

## A11: 64-byte Compact workspace isolation

- **Assumption**: A5 DCache line size is 64 bytes.
- **Basis**: the local official `asc_dcci_single` example calls address `0x40` 64-byte aligned and
  describes one line as 32 `int16_t` values.
- **Risk**: an example is weaker than an explicit architectural constant, and the installed 9.1
  toolkit may document a different required granularity.
- **Server validation**: search cache-control headers/manuals for the cacheline constant and confirm
  production workspace allocation addresses. Test rejection and acceptance around `max_token=15/16`.
- **If false**: replace both Host checks with the confirmed line size. If production must support
  arbitrary `max_token`, change allocation stride to `AlignUp(max_token, values_per_line)` in the
  Manager and kernel as a separate workspace-contract patch.

## A12: single-core Resident Addrs prototype

- **Assumption**: preserving an eight-block launch while blocks 1-7 return immediately is supported,
  and block zero can cover all requests with VF thread-stride loops.
- **Basis**: no cross-block synchronization is needed; all prefix/output ownership is local to block
  zero, and the public ABI/layout are unchanged.
- **Risk**: correctness should improve, but performance can regress due to lost outer-core
  parallelism.
- **Server validation**: A/B and profile this prototype before designing cacheline-safe multi-core
  emission.
- **If false**: use per-block private UB plus AIV MTE3 publication; do not restore adjacent direct GM
  stores from multiple private DCache instances.
