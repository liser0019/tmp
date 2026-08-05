# Scalar versus SIMT A/B validation

This plan has not been executed.

## Test harness rule

Every case must start from two independent clones:

```python
scalar_state = clone_state(initial_state)
simt_state = clone_state(initial_state)
```

Never run scalar and then feed its mutated state to SIMT. Use the same NPU stream policy and
synchronize before comparison.

After applying the two side-by-side patches and rebuilding, the same Python process has independent
callable entry points:

```python
from memfabric_hybrid import offload

offload.lru_resident_compact(...)              # scalar reference
offload.lru_resident_compact_simt(...)         # SIMT compat
offload.lru_resident_compact_simt_strict(...)  # corrected duplicate semantics

offload.compute_lru_resident_addrs(...)              # scalar reference
offload.compute_lru_resident_addrs_simt(...)         # SIMT compat
offload.compute_lru_resident_addrs_simt_strict(...)  # corrected clamp semantics
```

These are real Python/tensor wrappers, not merely symbols checked by `nm`. All calls remain
asynchronous; initialize the offload module normally first, and synchronize the relevant NPU
stream before reading outputs.

Also test the raw public SIMT APIs before initialization. They bypass `AccOffloadEntryManager` and
must return `OFFLOAD_UNLOAD` when the optional launch symbols have not been loaded; a crash or an
implicit launch is a failure.

## Compact comparisons

Compare exactly after every round:

```text
last_req_ids
slot_to_token
lru_slots
current_slots
miss_count
miss_tokens
miss_slots
```

`token_mark`, `token_pos`, and `epochs` are internal workspace. Their byte representation need not
match, but repeated multi-round external state must match the selected oracle.

### Required cases

```text
num_reqs: 0, 1, <8, 8, >8
topk: 0, 1, >SIMT thread count
capacity: 0, 1, >SIMT thread count
max_token: 15 (SIMT Host rejection), 16 (aligned-stride minimum), 4096
first request all miss
second request all hit
partial hit/miss
request ID change
stable_prefix_len: negative, 0, max_token, shortened value
invalid token: -1 and max_token
miss count greater than capacity
epoch reset threshold - 1
multi-round randomized state
```

### Duplicate-token oracle

First compare Scalar against compat SIMT, including duplicate inputs and multi-round state. They
must match exactly. Then compare strict SIMT against an independent first-occurrence CPU oracle;
strict is expected to differ from Scalar/compat on duplicate misses.

## Resident-address comparisons

Initialize all descriptor buffers with the same sentinel, then compare:

```text
num_tokens_buffer
gvas_buffer[:num_tokens]
addr_buffer[:num_tokens]
size_buffer[:num_tokens]
```

Skipped invalid descriptors intentionally leave sentinel holes.

Required cases:

```text
zero miss
single request/single miss
multiple requests and num_reqs > 8
topk greater than SIMT thread count
different K/V token byte sizes
non-identity block table
multiple block sizes
invalid token, slot, and block ID
addresses near but not beyond int64 limits
```

For normal compat A/B, assert on the Host/test side that every device `miss_count` is within
`[0, topk]`; the asynchronous raw-address Host ABI cannot inspect it. For a deliberate
`miss_count > topk` case, do not run compat/Scalar against production-sized buffers because their
raw emission behavior is unsafe. Compare strict SIMT to the clamped CPU oracle instead.

## Determinism

Run each fixed input at least 100 times and compare every output bit. Run the largest stress case
1000 times. Include repeated duplicate-token compat state to exercise the deterministic
last-LRU-occurrence rule. Any variance is a failure and should be investigated as a data race,
missing VF ordering operation, or missing DCache writeback.

## Multi-round state machine

Use sequences rather than isolated calls:

```text
round 1: new req_id, all misses
round 2: same req_id, all hits
round 3: stable prefix shortened
round 4: partial overlap
round 5: req_id changed
```

Compare state after every round, especially exact LRU order.

## vLLM integration

Keep copy on CPU and change only the LRU operator selection:

```bash
export VLLM_ASCEND_SPARSE_KV_LRU_BACKEND=npu
export VLLM_ASCEND_SPARSE_KV_COPY_BACKEND=cpu
```

The vLLM-Ascend Manager source is not present in this checkout, so no executable Manager patch is
fabricated here. Before integration testing, apply the selector in the actual customized Manager:

```text
VLLM_ASCEND_SPARSE_KV_LRU_IMPL=scalar
    compact -> lru_resident_compact
    addrs   -> compute_lru_resident_addrs

VLLM_ASCEND_SPARSE_KV_LRU_IMPL=simt
    compact -> lru_resident_compact_simt
    addrs   -> compute_lru_resident_addrs_simt

VLLM_ASCEND_SPARSE_KV_LRU_IMPL=simt_strict
    compact -> lru_resident_compact_simt_strict
    addrs   -> compute_lru_resident_addrs_simt_strict
```

Validate the value during Manager initialization and reject unknown strings. Select both operators
as one pair; do not mix compat Compact with strict Addrs. A directly applicable patch requires the
server's exact `sparse_kv_offload_manager.py` revision and is marked `NEEDS_SERVER_CONFIRMATION`.

Run the established `exp/npu-lru-cpu-copy-vllm` flow first with scalar and then with SIMT. Cover
identical prompts, partially shared prompts, unrelated prompts, and repeated multi-turn requests.

Check:

```text
request success and output equality
equal hit/miss counts
no random differences
no 507035
no vector core exception
EngineCore remains alive
```

## Performance gate

Only after correctness and determinism pass, record scalar and SIMT P50/P90/P99 kernel latency for
multiple num_reqs/topk/capacity combinations and end-to-end vLLM request latency.

If slower, inspect VF launch count, O(N^2) stable-rank work, DCache misses, branch divergence, UB
pressure, and Resident Addrs' deliberately single-core emission. Do not infer improvement from
SIMT syntax.

## Default switch

After all gates pass, apply the patch after the two side-by-side patches:

```bash
git apply --check src/acc_offload/csrc/generated/switch_default_to_simt.patch
git apply src/acc_offload/csrc/generated/switch_default_to_simt.patch
```

Rebuild and repeat a smoke subset. Keep the scalar symbols and source in the library/repository for
rollback.

The switched default API must still execute the complete shared SIMT Host validation. Add negative
Host tests before any production/vLLM run:

```text
Compact default rejects a workspace base not aligned to 64 bytes
Compact default rejects max_token % 16 != 0
Compact default rejects dimensions whose aligned UB budget exceeds 216 KiB
Compact default rejects dimension/index products that overflow the checked ranges
Resident Addrs default rejects invalid block/token sizes and negative dimensions
Resident Addrs default rejects descriptor-count, UB-size, and int64 address-range overflow
```

Each case must return the documented Host error without launching a Kernel or mutating output/state.
Then run valid default-Compat inputs and compare them to the pre-switch explicit Compat SIMT entry.
The results and return codes must match. The default patch must never select Strict semantics.
