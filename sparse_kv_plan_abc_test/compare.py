"""Standalone SparseKvPlan correctness and device-duration benchmark."""
import argparse
import csv
import ctypes as C
import hashlib
import json
from pathlib import Path

import numpy as np

TOPK = 2048
CONTEXT = 358400
PAGE = 64
OK = np.iinfo(np.int32).max
STATUS = 7


class Plan:
    def __init__(self, torch, inputs, state, capacity, opapi):
        self.torch = torch
        self.inputs = inputs
        self.state = state
        ptr, i64, u64 = C.c_void_p, C.c_int64, C.c_uint64
        api = C.CDLL(str(opapi))
        base = C.CDLL("libnnopbase.so")
        acl = C.CDLL("libascendcl.so")
        acl.aclGetRecentErrMsg.restype = C.c_char_p
        self.error = acl.aclGetRecentErrMsg
        base.aclCreateTensor.argtypes = [C.POINTER(i64), u64, C.c_int, C.POINTER(i64),
                                        i64, C.c_int, C.POINTER(i64), u64, ptr]
        base.aclCreateTensor.restype = ptr
        base.aclDestroyTensor.argtypes = [ptr]
        base.aclDestroyTensor.restype = C.c_int
        self.destroy = base.aclDestroyTensor
        query = api.aclnnSparseKvPlanGetWorkspaceSize
        query.argtypes = [ptr] * 6 + [i64] * 3 + [ptr] * 11 + [C.POINTER(u64), C.POINTER(ptr)]
        query.restype = C.c_int
        self.execute = api.aclnnSparseKvPlan
        self.execute.argtypes = [ptr, u64, ptr, ptr]
        self.execute.restype = C.c_int
        self.descriptors = []
        try:
            for tensor in [*inputs, *state]:
                shape = (i64 * tensor.ndim)(*tensor.shape)
                strides = (i64 * tensor.ndim)(*tensor.stride())
                dtype = 9 if tensor.dtype == torch.int64 else 3
                descriptor = base.aclCreateTensor(shape, tensor.ndim, dtype, strides, 0, 2, shape,
                                                  tensor.ndim, tensor.data_ptr())
                if not descriptor:
                    raise RuntimeError(f"aclCreateTensor failed: {self.error()!r}")
                self.descriptors.append(descriptor)
            self.size, self.executor = u64(), ptr()
            rc = query(*self.descriptors[:6], capacity, CONTEXT, PAGE, *self.descriptors[6:],
                       C.byref(self.size), C.byref(self.executor))
            if rc:
                raise RuntimeError(f"GetWorkspaceSize failed: {rc}, {self.error()!r}")
            self.scratch = torch.empty(max(self.size.value, 1), dtype=torch.uint8, device=inputs[0].device)
        except BaseException:
            self.close()
            raise

    def run(self):
        stream = self.torch.npu.current_stream().npu_stream
        rc = self.execute(self.scratch.data_ptr(), self.size, self.executor, stream)
        if rc:
            raise RuntimeError(f"aclnnSparseKvPlan failed: {rc}, {self.error()!r}")

    def close(self):
        for descriptor in self.descriptors:
            self.destroy(descriptor)
        self.descriptors.clear()


def capacity_for(width):
    return 4096 if width <= 2 else 8192 if width <= 4 else 16384


def make_inputs(batch, width, distribution):
    rng = np.random.default_rng(2026)
    rows = batch * width
    query = np.empty((rows, TOPK), dtype=np.int32)
    if distribution in ("cold_overflow", "hot_overflow", "limit", "limit_plus_one"):
        assert width == 8
        counts = {
            "cold_overflow": [1280] * 8,
            "hot_overflow": [1300] * 4 + [100] * 4,
            "limit": [1024, 1024, 1024, 1023] + [100] * 4,
            "limit_plus_one": [1024] * 4 + [100] * 4,
        }[distribution]
        shard = CONTEXT // 4
        for row, count in enumerate(counts):
            # Strictly ascending within each row, with ties between sources.
            query[row] = np.concatenate((
                np.arange(count) + row * 997,
                np.arange(TOPK - count) * 100 + shard + row * 31,
            ))
        for request in range(1, batch):
            query[request * width:(request + 1) * width] = query[:width]
    else:
        for request in range(batch):
            keys = rng.choice(CONTEXT, size=(width + 1) * (TOPK // 2), replace=False)
            shared, own = keys[:TOPK // 2], keys[TOPK // 2:].reshape(width, -1)
            for row in range(width):
                query[request * width + row] = np.sort(np.concatenate((shared, own[row])))
    stable = np.full(rows, CONTEXT, dtype=np.int32)
    visible = stable.copy()
    if distribution == "short":
        query[-1, -15:] = -1
        visible[-2] = CONTEXT // 2
        stable[-1] = CONTEXT - 64
    return [np.arange(batch, dtype=np.int64) + 123, query, stable, visible,
            np.repeat(np.arange(batch, dtype=np.int32), width), np.array([rows], dtype=np.int32)]


def initial_state(inputs, capacity, hot):
    requests, query, _, _, _, _ = inputs
    rows = query.shape[0]
    width = rows // len(requests)
    def full(shape, value):
        return np.full(shape, value, dtype=np.int32)

    state = [
        np.full(rows, -1, dtype=np.int64), full((rows, capacity), -1),
        np.tile(np.arange(capacity, dtype=np.int32), (rows, 1)), full(query.shape, -1),
        full(rows, 0), full(query.shape, -1), full(query.shape, -1),
        full(rows * 1024, OK), full(rows, 0), full(rows, -1), full((rows, capacity // PAGE), -1),
    ]
    if hot:
        rng = np.random.default_rng(314159)
        for group, request in enumerate(requests):
            first = group * width
            tokens = np.unique(query[first:first + width])
            tokens = tokens[tokens >= 0]
            keep = tokens[np.arange(len(tokens)) % 4 != 0]
            others = np.setdiff1d(np.arange(CONTEXT, dtype=np.int32), tokens)
            contents = np.concatenate((keep, rng.choice(others, capacity - len(keep), replace=False)))
            rng.shuffle(contents)
            state[0][first] = request
            state[1][first] = contents
            state[2][first] = rng.permutation(capacity)
            state[8][first] = int(width > 1)
    return state


def golden(inputs, initial, capacity):
    expected = [x.copy() for x in initial]
    requests, query, stable, visible, request_indices, active = inputs
    rows = query.shape[0]
    width = rows // len(requests)
    expected[STATUS][:rows] = OK
    for first in range(0, int(active[0]), width):
        end = first + width
        request = requests[request_indices[first]]
        mode = int(width > 1)
        reset = initial[0][first] != request or initial[8][first] != mode
        valid = (query[first:end] >= 0) & (query[first:end] < visible[first:end, None])
        tokens = np.unique(query[first:end][valid])
        cache = np.full(capacity, -1, dtype=np.int32) if reset else initial[1][first].copy()
        order = np.arange(capacity, dtype=np.int32) if reset else initial[2][first].copy()
        cache[cache >= stable[first:end].min()] = -1
        hit_mask = np.isin(cache[order], tokens)
        hits, evictable = order[hit_mask], order[~hit_mask]
        missing = np.setdiff1d(tokens, cache[hits])
        count = len(missing)
        miss_slots = evictable[:count]
        assert len(miss_slots) == count
        cache[miss_slots] = missing
        owner = np.full(CONTEXT, -1, dtype=np.int32)
        for slot in hits:
            owner[cache[slot]] = slot
        owner[missing] = miss_slots
        expected[0][first] = request
        expected[1][first] = cache
        expected[2][first] = np.concatenate((evictable[count:], miss_slots, hits))
        expected[3][first:end] = -1
        expected[3][first:end][valid] = owner[query[first:end][valid]]
        expected[4][first:end] = np.clip(count - np.arange(width) * TOPK, 0, TOPK)
        for index, values in ((5, missing), (6, miss_slots)):
            flat = expected[index][first:end].reshape(-1)
            flat.fill(-1)
            flat[:count] = values
        expected[8][first] = mode
        expected[8][first + 1:end] = 2
        expected[9][first:end] = first
        expected[10][first:end] = first * (capacity // PAGE) + np.arange(capacity // PAGE, dtype=np.int32)
    return expected


def readback(tensors):
    return [tensor.cpu().numpy().copy() for tensor in tensors]


def compare(actual, expected, rows, ignore_status=False):
    for i, (a, e) in enumerate(zip(actual, expected)):
        if i == STATUS:
            if ignore_status:
                continue
            a, e = a[:rows], e[:rows]
        np.testing.assert_array_equal(a, e, err_msg=f"state tensor {i}")


def digest(arrays):
    sha = hashlib.sha256()
    for arr in arrays:
        sha.update(str((arr.shape, arr.dtype)).encode())
        sha.update(arr.tobytes(order="C"))
    return sha.hexdigest()


class Fixture:
    def __init__(self, torch, device, tag, opapi, batch, width, distribution, hot):
        self.torch, self.tag = torch, tag
        self.capacity = capacity_for(width)
        self.host_inputs = make_inputs(batch, width, distribution)
        self.rows = batch * width
        self.initial = initial_state(self.host_inputs, self.capacity, hot)
        self.expected = golden(self.host_inputs, self.initial, self.capacity)
        def guarded(arrays):
            views, storage = [], []
            for array in arrays:
                src = torch.from_numpy(array).to(device)
                backing = torch.full((array.size + 32,), 0x5A5A5A5A, dtype=src.dtype, device=device)
                view = backing[16:-16].view(src.shape)
                view.copy_(src)
                views.append(view)
                storage.append(backing)
            return views, storage
        self.inputs, input_guards = guarded(self.host_inputs)
        self.state, state_guards = guarded(self.initial)
        self.guards = input_guards + state_guards
        self.initial_device = [tensor.clone() for tensor in self.state]
        torch.npu.synchronize()
        self.plan = Plan(torch, self.inputs, self.state, self.capacity, opapi)

    def restore(self):
        for dest, source in zip(self.state, self.initial_device):
            dest.copy_(source)

    def check_inputs(self):
        for i, (actual, expected) in enumerate(zip(readback(self.inputs), self.host_inputs)):
            np.testing.assert_array_equal(actual, expected, err_msg=f"read-only input {i}")
        for buffer in self.guards:
            for edge in (buffer[:16], buffer[-16:]):
                np.testing.assert_array_equal(edge.cpu().numpy(), 0x5A5A5A5A)

    def check(self):
        self.check_inputs()
        actual = readback(self.state)
        compare(actual, self.expected, self.rows)
        actual[STATUS] = actual[STATUS][:self.rows]
        return digest(actual)


def measure(torch, profiler, f, output, warmup, repeat):
    f.plan.run()
    torch.npu.synchronize()
    fingerprint = f.check()
    trace = output / f.tag / "trace"
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        schedule=profiler.schedule(wait=0, warmup=warmup, active=repeat, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(trace)),
    ) as timing:
        for _ in range(warmup + repeat):
            f.restore()
            f.plan.run()
            torch.npu.synchronize()
            timing.step()
    assert f.check() == fingerprint
    (csv_path,) = trace.rglob("kernel_details.csv")
    with csv_path.open() as stream:
        records = [row for row in csv.DictReader(stream) if row["Name"].strip() == "SparseKvPlan"]
    assert len(records) == repeat, (f.tag, len(records), repeat, csv_path)
    assert len({r["Step Id"] for r in records}) == repeat
    (blocks,) = {int(r["Block Num"]) for r in records}
    samples = [float(r["Duration(us)"]) for r in records]
    result = dict(input=digest(f.host_inputs + f.initial), state=fingerprint, blocks=blocks,
                  samples=samples, p50=float(np.percentile(samples, 50)),
                  p95=float(np.percentile(samples, 95)), raw=str(csv_path))
    (trace.parent / "case.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS", f.tag, blocks, result["p50"], result["p95"], flush=True)


def retry(f, baseline):
    # A malformed group followed by the exact same valid inputs and workspace.
    batch = len(f.host_inputs[0])
    first_bad = (batch // 2) * (f.rows // batch)
    f.inputs[4][first_bad] = -1
    f.plan.run()
    f.torch.npu.synchronize()
    assert f.state[STATUS][first_bad].item() == -1
    # Keep the workspace, restore only cache and output tensors to isolate status.
    for i, (dest, source) in enumerate(zip(f.state, f.initial_device)):
        if i != STATUS:
            dest.copy_(source)
    f.inputs[4][first_bad] = int(f.host_inputs[4][first_bad])
    f.plan.run()
    f.torch.npu.synchronize()
    f.check_inputs()
    after = readback(f.state)
    compare(after, f.expected, f.rows, ignore_status=baseline)
    if baseline:
        assert after[STATUS][first_bad] == -1, "baseline stale-status regression did not reproduce"
        print("EXPECTED_FAILURE retry: stale -1 with otherwise correct outputs", flush=True)
        return
    assert after[STATUS][first_bad] == OK
    # Recreate a rejection, then remove that whole request from the active prefix.
    f.inputs[4][first_bad] = -1
    f.plan.run()
    f.torch.npu.synchronize()
    assert f.state[STATUS][first_bad].item() == -1
    f.inputs[4][first_bad] = int(f.host_inputs[4][first_bad])
    f.inputs[-1].fill_(first_bad)
    f.plan.run()
    f.torch.npu.synchronize()
    assert (f.state[STATUS][:f.rows] >= 0).all().item()
    # Global invalid active_rows reports one error. A following no-op clears it.
    f.inputs[-1].fill_(first_bad - 1)
    f.plan.run()
    f.torch.npu.synchronize()
    assert f.state[STATUS][0].item() == -1
    f.inputs[-1].zero_()
    f.plan.run()
    f.torch.npu.synchronize()
    assert (f.state[STATUS][:f.rows] >= 0).all().item()
    print("PASS retry: stale status cleared for active, inactive and no-op calls", flush=True)


def concurrent(torch, device, opapi, batch):
    streams = [torch.npu.Stream(), torch.npu.Stream()]
    fixtures = []
    try:
        for index in range(2):
            fixtures.append(Fixture(torch, device, f"stream{index}", opapi, batch, 8, "normal", True))
        for _ in range(5):
            for stream, f in zip(streams, fixtures):
                with torch.npu.stream(stream):
                    f.restore()
                    f.plan.run()
            torch.npu.synchronize()
            for f in fixtures:
                f.check()
        print("PASS two-stream correctness", flush=True)
    finally:
        for f in fixtures:
            f.plan.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("before", "after"), required=True)
    parser.add_argument("--opapi", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=14)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--phase", choices=("normal", "boundary", "streams"), required=True)
    parser.add_argument("--skip-retry", action="store_true",
                        help="Keep the invalid-input retry gate out of a performance-only run")
    args = parser.parse_args()
    if args.batch < 1 or args.warmup < 1 or args.repeat < 1:
        parser.error("batch, warmup and repeat must be positive")
    import torch
    import torch_npu
    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"
    print("RUN", args.version, args.phase, args.opapi, torch.__version__, torch_npu.__version__, flush=True)
    if args.phase == "streams":
        concurrent(torch, device, args.opapi, args.batch)
        return
    if args.phase == "normal":
        cases = [("mtp3-cold", 4, "normal", False), ("mtp3-hot", 4, "normal", True),
                 ("mtp7-cold", 8, "normal", False), ("mtp7-hot", 8, "normal", True)]
    else:
        cases = [("mtp7-cold-overflow", 8, "cold_overflow", False),
                 ("mtp7-hot-overflow", 8, "hot_overflow", True),
                 ("mtp7-length-4095", 8, "limit", True),
                 ("mtp7-length-4096", 8, "limit_plus_one", True)]
    if args.version == "after":
        cases.reverse()
    for tag, width, distribution, hot in cases:
        f = Fixture(torch, device, tag, args.opapi, args.batch, width, distribution, hot)
        try:
            measure(torch, torch_npu.profiler, f, args.output, args.warmup, args.repeat)
        finally:
            f.plan.close()
    if args.phase == "normal" and not args.skip_retry:
        for batch in (2, 17, 33):
            f = Fixture(torch, device, f"retry-b{batch}", args.opapi, batch, 4, "short", True)
            try:
                retry(f, args.version == "before")
            finally:
                f.plan.close()


if __name__ == "__main__":
    main()
