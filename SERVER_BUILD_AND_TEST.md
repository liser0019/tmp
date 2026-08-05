# Server build and first-run guide

These commands are instructions only. They were not executed in the offline workspace.

## 1. Preserve the baseline

Before applying any patch, save:

```bash
git rev-parse HEAD
git status --short
cp /path/to/libmf_hybm_accoffload.so /path/to/libmf_hybm_accoffload.scalar.so
cp /path/to/libmf_hybm_accoffload_kernel.so /path/to/libmf_hybm_accoffload_kernel.scalar.so
```

Also record the exact CANN, bisheng, torch, and torch-npu versions and the previously successful
build command.

## 2. Verify SIMT headers before compiling

```bash
export CANN_ROOT="${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH}}"
rg -n "VF_CALL|GetThreadIdx|GetThreadNum|asc_vf_call|asc_sync_data_barrier|asc_dci|asc_dcci_entire_(all|out)|UintDiv" \
  "${CANN_ROOT}/include"
```

Expected target environment:

```text
SoC: Ascend950PR_957b
architecture: dav-c310
CANN: 9.1.0
Python: 3.11.10
torch: 2.10.0
torch-npu: 2.10.0.post1.dev20260613
```

## 3. Apply side-by-side patches

From the repository root:

```bash
git apply --check src/acc_offload/csrc/generated/acc_offload_operators_simt.patch
git apply src/acc_offload/csrc/generated/acc_offload_operators_simt.patch
git apply --check src/acc_offload/csrc/generated/build_simt_side_by_side.patch
git apply src/acc_offload/csrc/generated/build_simt_side_by_side.patch
```

Do not apply `switch_default_to_simt.patch` yet.

The default-switch patch is intentionally based on the Host code produced by the first two patches;
therefore check/apply it only after those patches, and only after all A/B gates pass. It routes the
old public API through the validated Compat SIMT wrapper. It must never be applied as a standalone
replacement of low-level `OffloadOps*` calls.

## 4. Build

Use the same packaging path that built the scalar kernels. The actual AscendC build occurs in
`script/run_pkg_maker/install.sh`, not the normal CMake/Bazel operator targets.

Capture the complete log:

```bash
bash script/build_and_pack_run.sh 2>&1 | tee simt_build.log
rg -n "error|warning|simt|VF_CALL|UB|DCache" simt_build.log
```

If your established build command differs, use it unchanged and retain its complete log.

## 5. Compile failures

### SIMT wrapper symbol missing

If `Simt::VF_CALL` or related wrappers are missing, search for the documented C API equivalents:

```bash
rg -n "asc_vf_call|threadIdx|blockDim|__launch_bounds__|__ubuf__" "${CANN_ROOT}/include"
```

Translate only API spelling. Preserve thread ownership and phase order.

### `__local_mem__` rejected

Confirm whether CANN 9.1 expects `__ubuf__`. Check examples installed with the exact toolkit. Do not
replace shared UB pointers with unprotected GM scratch.

### Runtime division rejected

Search the installed `Simt::UintDiv` signature and its required magic-number helper. Compute those
parameters in the Host wrapper and pass them only to the internal kernel; public ABI stays unchanged.

### UB or DCache failure

The skill requires 40960 bytes for SIMT DCache. Record actual topk/capacity/num_reqs maxima and the
compiler UB allocation report. This raw kernel has no standard tiling function, so use only the raw
launch configuration documented by CANN 9.1.

### DSB/DCCI symbol missing

The generated code uses `asc_sync_data_barrier(mem_dsb_t::DSB_ALL)` after dependent VFs and
`asc_dcci_entire_all()` before kernel exit. If either spelling is rejected, locate the exact 950
clean+invalidate/fence API in the active toolkit. Do not re-add entry `asc_dci()` casually: the
official reference says it discards dirty lines. Do not remove writeback, replace it with
`PipeBarrier<PIPE_ALL>`, or add a flag that disables kernel-end DCCI without confirming semantics.

### Compact workspace alignment rejected

Compat and strict Compact SIMT require both token workspace base addresses to be 64-byte aligned
and `max_token % 16 == 0`. This isolates per-core dirty cache lines while retaining the old
`[8][max_token]` allocation. Do not weaken the check until the server confirms another cacheline
size. Unsupported shapes must continue to use Scalar, or receive a separate aligned-stride Manager
allocation change.

## 6. Symbol inspection

After a successful build:

```bash
nm -D /path/to/libmf_hybm_accoffload_kernel.so | \
  rg "OffloadOpsLruCompact(Simt|SimtStrict)?|OffloadOpsComputeLruResidentAddrs(Simt|SimtStrict)?"
```

All six low-level symbols must coexist before A/B testing. Also verify the Host library exports and
the Python module exposes the four new callable wrappers; `nm` alone is not an A/B test.

## 7. First run

First call each new public SIMT API before `offload.initialize()` and verify it returns the project's
`OFFLOAD_UNLOAD` path rather than crashing. Then initialize normally, start with one request, small
topk/capacity, and copy backend kept on CPU. Initialize every state/output buffer explicitly,
synchronize after each test, and capture device logs.

Do not apply the default-switch patch until all checks in `SERVER_AB_VALIDATION.md` pass.

When those checks eventually pass, validate the complete patch sequence in a clean checkout:

```bash
git apply src/acc_offload/csrc/generated/acc_offload_operators_simt.patch
git apply src/acc_offload/csrc/generated/build_simt_side_by_side.patch
git apply --check src/acc_offload/csrc/generated/switch_default_to_simt.patch
git apply src/acc_offload/csrc/generated/switch_default_to_simt.patch
git diff --check
```

Before rebuilding, inspect the resulting `acc_offload_launch.h`: the two original default methods
must return through `AccOffloadLruCompactSimt(..., false)` and
`AccOffloadComputeLruResidentAddrsSimt(..., false)`. The patch must contain no direct
`OffloadOpsLruCompactSimt` or `OffloadOpsComputeLruResidentAddrsSimt` call.
