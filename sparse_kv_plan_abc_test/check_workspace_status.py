"""Check the public Plan workspace status across MTP0 to MTP1 reuse."""
import argparse
from pathlib import Path

import numpy as np

from compare import OK, STATUS, Plan, compare, golden, initial_state, make_inputs, readback


def launch(torch, device, inputs, state, workspace, opapi):
    device_inputs = [torch.from_numpy(array).to(device) for array in inputs]
    device_state = [workspace if i == STATUS else torch.from_numpy(array).to(device)
                    for i, array in enumerate(state)]
    plan = Plan(torch, device_inputs, device_state, 4096, opapi)
    try:
        plan.run()
        torch.npu.synchronize()
        for actual, expected in zip(readback(device_inputs), inputs):
            np.testing.assert_array_equal(actual, expected, err_msg="read-only Plan input")
        return readback(device_state)
    finally:
        plan.close()


def check(torch, device, opapi, batch, before, seed_marker):
    rows = 2 * batch
    valid = make_inputs(batch, 2, "normal")
    initial = initial_state(valid, 4096, hot=False)
    backing = torch.full((initial[STATUS].size + 32,), 0x5A5A5A5A, dtype=torch.int32, device=device)
    workspace = backing[16:-16]
    workspace.fill_(int(OK))

    if seed_marker:
        # Isolate cleanup while keeping all Plan inputs valid.
        workspace[1] = -1
    else:
        # Row 1 leads an MTP0 request, then becomes the first MTP1 group's follower.
        invalid = [array.copy() for array in valid]
        invalid[0] = np.arange(rows, dtype=np.int64) + 123
        invalid[4] = np.arange(rows, dtype=np.int32)
        invalid[4][1] = -1
        first = launch(torch, device, invalid, initial_state(invalid, 4096, hot=False), workspace, opapi)
        if first[STATUS][1] != -1:
            raise AssertionError(f"MTP0 did not leave the expected rejection flag in row 1: {first[STATUS][1]}")

    actual = launch(torch, device, valid, initial, workspace, opapi)
    expected = golden(valid, initial, 4096)
    if before:
        expected[STATUS][1] = -1
    compare(actual, expected, rows)
    np.testing.assert_array_equal(backing[:16].cpu().numpy(), 0x5A5A5A5A)
    np.testing.assert_array_equal(backing[-16:].cpu().numpy(), 0x5A5A5A5A)
    origin = "seeded" if seed_marker else "device-rejection"
    outcome = "REPRODUCED" if before else "PASS"
    print(f"{outcome} MTP1 batch={batch} source={origin} row1=-1 -> {actual[STATUS][1]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opapi", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--expect", choices=("stale", "cleared"), required=True)
    args = parser.parse_args()
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"
    # For 56/64 AIVs, MTP1 takes cooperative and one-AIV-per-group launches.
    failures = 0
    for seed_marker in (True, False):
        for batch in (1, 33):
            try:
                check(torch, device, args.opapi, batch, args.expect == "stale", seed_marker)
            except AssertionError as exc:
                print(f"FAIL batch={batch} seed_marker={seed_marker}: {exc}", flush=True)
                failures += 1
    if failures:
        raise SystemExit(f"{failures} workspace status checks failed")


if __name__ == "__main__":
    main()
