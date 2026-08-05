# Ascend A5 LRU operators SIMT design

## Status and evidence labels

- **SOURCE_CONFIRMED**: derived from the checked-in scalar implementation or public ABI.
- **SKILL_CONFIRMED**: explicitly described by `ascendc-operator-a5-migration` and its SIMT references.
- **DESIGN**: deterministic design decision that still needs compilation and A/B validation.
- **NEEDS_SERVER_CONFIRMATION**: cannot be verified without the CANN 9.1 dav-c310 toolchain.

This directory is an offline source proposal. It has not been compiled or run on Ascend 950.
The current O(N^2) rank construction is a SIMT correctness prototype, not a final performance claim.

## Common launch contract

- **SOURCE_CONFIRMED**: both outer kernels launch exactly eight AIV blocks.
- **DESIGN**: Compact block `i` keeps processing rows `i, i + 8, i + 16, ...`.
- **DESIGN**: Resident Addrs still launches eight blocks for ABI/build-contract stability, but this
  correctness prototype allows only block zero to emit descriptors. The other seven blocks return
  before any DCache-backed GM access.
- **SKILL_CONFIRMED**: a SIMT VF is declared with `__simt_vf__`, `__aicore__`, and
  `LAUNCH_BOUND(2048)`, then launched through `Simt::VF_CALL`.
- Runtime VF thread count is `min(2048, work_items)`. Stride loops cover shapes larger than 2048.
- No cross-block barrier or cross-block temporary state is used.
- The public C ABI and the per-core workspace shapes remain unchanged.

### SIMT API evidence used

- Kernel/VF declaration, thread ID/count, launch: migration skill
  `references/l3-simt-optimization-guide.md`, sections “SIMT 编程模型三要素” and
  “__local_mem__ 访问详解”.
- VF ordering and UB handoff: `references/simt/SIMD与SIMT混合编程.md`, section
  “抽象硬件架构” and its gather→SIMD→DataCopy example.
- Memory-access completion: `references/simt/sync/asc_sync_data_barrier.md`.
- GM cache writeback: `references/simt/cache_ctrl/asc_dcci.md`.
- DCache/UB reservation: `references/l1-implementation-guide.md` “UB 预留规范” and the L3 guide
  “SIMT DCache 与 UB 关系”.

No atomic API or intra-block thread barrier is used. Exact wrapper spellings and DCCI behavior must
still be checked against the server's CANN 9.1 headers.

## `lru_resident_compact`

### Scalar stages

The reference kernel loads one row into UB, resets state when the request ID changes, clamps the
stable prefix, advances a per-block epoch, marks top-k tokens, classifies resident slots in old LRU
order, builds misses, assigns oldest evictable slots, and writes the following stable order:

```text
unassigned evictable slots + assigned miss slots + hit slots
```

The existing scalar source records the first token position but does not filter later duplicate
positions in its miss loop. Two explicitly named modes are provided:

- `OffloadOpsLruCompactSimt` is **compat mode** and reproduces the scalar duplicate-miss behavior.
- `OffloadOpsLruCompactSimtStrict` is **strict mode** and ignores later duplicate positions.

The side-by-side Python API exposes both; the default-switch patch selects compat mode only.

### Per-row memory

- `topk_indices`, old `lru_slots`, `slot_to_token`, and the three top-k outputs are staged in
  block-private UB, as in the scalar kernel.
- `hit_slots`, `evictable_slots`, `assigned_slots`, and `miss_positions` are UB scratch buffers.
- `token_mark` and `token_position` remain in the existing per-block GM workspace because
  `max_token` is too large and dynamic for UB.
- `epochs[block]` remains owned by exactly one outer AIV block.
- Epoch, request-ID, and miss-count scalar stores retain UB-to-GM `DataCopyPad` staging to avoid
  cached scalar writes to adjacent per-block values.

Approximate allocated UB before alignment is:

```text
6 * topk * sizeof(int32_t) + 4 * capacity * sizeof(int32_t) + scalar staging
```

This is close to the scalar allocation, but an A5 SIMT build additionally needs the 40 KiB DCache
reservation described by the migration skill.

### Deterministic first occurrence

Each top-k position is owned by one thread. Position `p` scans `[0, p)` and writes
`token_mark[token]` and `token_position[token]` only if no earlier equal token exists. Therefore
each valid token has exactly one writer and `token_position[token]` is its minimum input position.
No atomic operation is used.

This fallback performs O(topk^2) total comparisons. It avoids inventing an unsupported atomic-min
or compare-and-swap API and is intentionally correctness-first.

### Hit and evictable compaction

After speculative suffix invalidation, each old LRU position independently computes its stable rank
by counting earlier entries with the same hit/evictable predicate. The entry writes to its unique
rank in `hit_slots` or `evictable_slots`. This is the direct definition of an exclusive prefix rank:

```text
rank(i) = sum(predicate(j), j < i)
```

It preserves old LRU relative order without unordered `AtomicAdd(counter, 1)` append.

### Miss compaction and assignment

In compat mode a top-k position is a miss when it is valid and its own `current_slots[pos]` is
negative, exactly matching the scalar loop; later duplicate positions can therefore be misses. In
strict mode the first-occurrence predicate is additionally required. Each participating position
computes its stable miss rank from preceding positions.

```text
assign_count = min(local_miss_count, evictable_count)
miss rank m -> evictable_slots[m]
```

All local unique misses remain in `miss_tokens`, matching the existing buffer behavior when there
are more misses than available slots. Only assigned entries receive `miss_slots` and contribute to
`miss_count`.

### Final LRU order

For `E=evictable_count`, `A=assign_count`, and `H=hit_count`, destination positions are:

```text
[0, E-A)       <- evictable_slots[A:E]
[E-A, E)       <- assigned_slots[0:A]
[E, E+H)       <- hit_slots[0:H]
```

Each destination has one writer. Invalid input LRU entries are skipped, preserving the scalar
kernel's implicit requirement that normal state contains a complete slot permutation.

### Synchronization and races

The implementation intentionally avoids an intra-VF block barrier. Each stage is a separate
`Simt::VF_CALL`; the local official mixed-programming reference states that VFs on one AIV execute
in serial order and that completed VF results are written to UB or GM. After every dependent VF,
the outer AIV additionally executes `asc_sync_data_barrier(mem_dsb_t::DSB_ALL)` before reading UB
or issuing the next VF. `PipeBarrier<PIPE_ALL>` remains at MTE/UB boundaries.

SIMT writes `token_mark` and `token_position` through per-core DCache. The Host wrapper therefore
requires both workspace bases to be 64-byte aligned and `max_token * sizeof(int32_t)` to be a
multiple of 64 bytes. This preserves the existing `[8][max_token]` allocation while ensuring that
two cores never dirty one workspace cache line. The 64-byte value is derived from the official
`asc_dcci` example and remains a server confirmation item.

The previous entry `asc_dci()` was removed: the official reference explicitly says it invalidates
dirty lines without writeback. At exit the core executes `DSB_ALL` followed by
`asc_dcci_entire_all()`. The intended contract is to publish dirty workspace lines and invalidate
retained lines before a later invocation. Exact `entire_all` behavior and spelling still require
CANN 9.1 header/device confirmation; `PipeBarrier<PIPE_ALL>` is not treated as a cache clean.

No atomics are used. Race freedom depends on these persistent-state invariants, which are also
required by the scalar implementation:

1. `lru_slots[row]` contains each valid resident slot at most once.
2. one outer block owns each row and its token workspace.

Compat mode may legitimately create multiple resident slots for one duplicate token. Classification
preserves the scalar loop's deterministic last-LRU-occurrence winner: only the last matching LRU
entry writes `current_slots[first_position]`. Speculative invalidation is a separate preceding VF,
so no thread reads a slot while another thread is invalidating it.

### Expected gains and possible regressions

Parallel work includes reset, epoch clear, top-k marking, resident classification, stable list
construction, miss construction, assignment, and final reorder. Contiguous GM/UB copies remain
vector operations. Random token workspace access can benefit from A5 DCache.

For small top-k/capacity, VF launch overhead and direct-rank O(N^2) work can be slower than scalar.
After correctness validation, a second optimization may replace direct ranks with a shared-memory
scan after the exact CANN 9.1 `asc_syncthreads` contract is confirmed.

## `compute_lru_resident_addrs`

### Prefix

Only outer block zero loads the complete `miss_count` vector into its private UB. SIMT threads
independently compute exclusive request starts; thread zero computes the clamped total. The other
seven launched blocks return without touching input, output, or DCache. No cross-block prefix state
or global barrier is needed.

```text
count[r] = clamp(miss_count[r], 0, topk)
req_start[r] = sum(count[j], j < r)
total_misses = sum(count[r])
```

Block zero stores `num_tokens_buffer[0] = 2 * total_misses`. Descriptor generation does not read
that output value.

### Descriptor emission

Block zero processes every request. SIMT thread `t` processes miss indices
`t, t+thread_count, ...` within each request. The layout remains:

```text
K position = req_start[req] + idx
V position = total_misses + req_start[req] + idx
```

K/V GVA, resident addresses, and byte lengths use the existing formulas. K and V are not
interleaved. Every descriptor position has one writer, so no atomics or barriers are needed during
emission.

Invalid token/slot/block IDs skip their stores. Prefix and total still include the clamped count,
leaving the corresponding descriptor hole unchanged. Fixing that legacy behavior is outside this
SIMT patch.

Compat emission intentionally uses the raw positive `miss_count`, as the scalar implementation
does; its required caller invariant is `miss_count <= topk`. Strict emission clamps again to
`[0, topk]`. Device-buffer values cannot be inspected by the asynchronous Host wrapper, so the
invariant must be asserted by the A/B harness for compat tests.

Descriptor outputs are direct SIMT GM stores, but only block zero can dirty them. This removes the
cross-AIV lost-update case where adjacent request ranges share one Cacheline and two private caches
later write back different bytes of that line. Block zero executes `DSB_ALL` and
`asc_dcci_entire_all()` before exit; the following same-stream Copy kernel therefore does not rely
on implicit kernel-end writeback. The exact CANN 9.1 DCCI contract remains a server validation item.

### Prefix and multi-core design comparison

The selected single-emitter prototype needs no new ABI or GM workspace and eliminates cross-core
descriptor Cacheline ownership. It intentionally sacrifices outer-core parallelism. A later
performance version can use SIMT-to-private-UB followed by AIV `DataCopyPad`, or Cacheline-aligned
multi-block partitions, after exact CANN behavior and maximum shapes are known. A two-kernel scan
design would also need persistent `req_start` storage or internal stream allocation. None of these
optimizations belongs in the first correctness A/B.

### Access characteristics

- `miss_count`, prefix buffers, and output positions are contiguous.
- `block_table` is indexed by request and token block and may be non-coalesced.
- K/V output writes are coalesced for consecutive valid `idx` values.
- Runtime division/modulo in the SIMT VF is a server confirmation item.

## ABI and workspace

- `LRU_COMPACT_BLOCK_DIM`: unchanged at 8.
- `LRU_ADDRS_BLOCK_DIM`: unchanged at 8.
- `token_mark_workspace`: unchanged `[8, max_token]` int32.
- `token_pos_workspace`: unchanged `[8, max_token]` int32.
- `epochs`: unchanged `[8]` int32.
- No new Host-visible workspace is introduced.
- Compat/strict Compact SIMT requires 64-byte-aligned token-workspace bases and
  `max_token % 16 == 0`; Scalar remains available for unsupported shapes.
- New side-by-side C symbols use the exact old argument types and order.
- Host and Python call paths expose scalar, compat SIMT, and strict SIMT concurrently.
- Host validation rejects negative/oversized dimensions, UB budgets above 216 KiB, descriptor-count
  overflow, and scalar-parameter address ranges that cannot fit int64.
- `ValidateLruCompactSimtArgs` and `ValidateLruResidentAddrsSimtArgs` are the single Host validation
  helpers used by the explicit Compat/Strict SIMT wrapper.
- The optional default-switch patch changes only `AccOffloadLaunchApi` dispatch: the original
  default API forwards to the Compat SIMT wrapper, which invokes those same helpers. It does not
  replace calls with unchecked low-level `OffloadOps*Simt` launches.
- Unsupported alignment, UB size, dimensions, or address ranges return a Host error before launch.
  Strict semantics are never selected by the default-switch patch.
