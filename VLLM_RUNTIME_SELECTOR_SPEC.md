# vLLM-Ascend LRU runtime selector integration specification

Status: `NEEDS_SERVER_CONFIRMATION`.

The customized vLLM-Ascend Manager source is not present anywhere under the readable workspace, so
an executable unified diff cannot be generated safely. This file defines the minimal change to
apply after the exact `sparse_kv_offload_manager.py` revision is supplied. It must not be passed to
`git apply`.

## Configuration

Read once during Manager initialization:

```python
import os

_VALID_LRU_IMPLS = ("scalar", "simt", "simt_strict")

lru_impl = os.getenv("VLLM_ASCEND_SPARSE_KV_LRU_IMPL", "scalar").strip().lower()
if lru_impl not in _VALID_LRU_IMPLS:
    raise ValueError(
        "VLLM_ASCEND_SPARSE_KV_LRU_IMPL must be one of "
        f"{_VALID_LRU_IMPLS}, got {lru_impl!r}"
    )
```

The default remains `scalar`. Log the selected value once. Do not silently fall back for an invalid
value.

## Paired dispatch

Bind both operators as one immutable pair during initialization:

```python
if lru_impl == "scalar":
    self._lru_compact_op = offload.lru_resident_compact
    self._lru_addrs_op = offload.compute_lru_resident_addrs
elif lru_impl == "simt":
    self._lru_compact_op = offload.lru_resident_compact_simt
    self._lru_addrs_op = offload.compute_lru_resident_addrs_simt
else:
    self._lru_compact_op = offload.lru_resident_compact_simt_strict
    self._lru_addrs_op = offload.compute_lru_resident_addrs_simt_strict
```

Replace only the two existing direct calls with `self._lru_compact_op(...)` and
`self._lru_addrs_op(...)`. Do not change arguments, state allocation, Copy backend, attention
logic, or request scheduling.

Do not select the two operators independently: compat Compact and strict Addrs have different
boundary semantics and must not be mixed accidentally.

## Environment examples

```bash
export VLLM_ASCEND_SPARSE_KV_LRU_BACKEND=npu
export VLLM_ASCEND_SPARSE_KV_COPY_BACKEND=cpu

export VLLM_ASCEND_SPARSE_KV_LRU_IMPL=scalar
# restart EngineCore and run baseline

export VLLM_ASCEND_SPARSE_KV_LRU_IMPL=simt
# restart EngineCore and run compat A/B

export VLLM_ASCEND_SPARSE_KV_LRU_IMPL=simt_strict
# restart EngineCore and compare with the strict CPU oracle
```

## Required checks after the actual patch is generated

1. Existing deployments with the variable unset still select Scalar.
2. Unknown and empty values fail at startup with a clear error.
3. Each mode selects both functions from the same semantic family.
4. The Python module is initialized before either selected function is called.
5. Scalar and SIMT tests use fresh EngineCore processes and identical prompts/state.
6. `switch_default_to_simt.patch` remains unapplied throughout this A/B.

To turn this specification into `vllm_runtime_lru_impl.patch`, place the exact customized
vLLM-Ascend checkout (or at least its Manager file and environment configuration module) in the
workspace. Generate the unified diff against that revision and run its unit tests; do not use
placeholder paths or hunk locations.
