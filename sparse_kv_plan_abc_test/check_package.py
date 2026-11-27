"""Verify packaged kernel metadata before launching device tests."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("vendor", type=Path)
    p.add_argument("--require-sync", action="store_true")
    args = p.parse_args()
    entries = []
    for path in sorted(args.vendor.rglob("*.json")):
        if path.parent.name != "sparse_kv_plan":
            continue
        data = json.loads(path.read_text())
        if "intercoreSync" in data:
            entries.append((path, data))
            print(path, "coreType", data.get("coreType"), "intercoreSync", data["intercoreSync"])
    if not entries:
        raise SystemExit("No SparseKvPlan kernel metadata with intercoreSync was found.")
    if args.require_sync and not any(int(data["intercoreSync"]) != 0 for _, data in entries):
        raise SystemExit("The after vendor contains no SparseKvPlan kernel with hardware synchronization enabled.")


if __name__ == "__main__":
    main()
