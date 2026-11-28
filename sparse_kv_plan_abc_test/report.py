"""Compare matching cases collected by compare.py."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--normal-only", action="store_true", help="Report the four valid-input timing cases")
    args = parser.parse_args()
    root = args.root
    read = lambda side, tag: json.loads((root / side / tag / "case.json").read_text())
    normal = ["mtp3-cold", "mtp3-hot", "mtp7-cold", "mtp7-hot"]
    boundary = [] if args.normal_only else [
        "mtp7-cold-overflow", "mtp7-hot-overflow", "mtp7-length-4095", "mtp7-length-4096"
    ]
    lines = [
        "# SparseKvPlan ABC 修复前后对照", "",
        "单位为 μs。只统计目标 SparseKvPlan 设备 kernel Duration。对照输入和公开输出哈希完全一致。",
    ]
    if boundary:
        lines.extend([
            "边界组默认只验证修复版。旧版如果通过可选门禁，才为相应工况计算耗时比。",
            "独立双流用例检查正确性。",
        ])
    lines.extend([
        "原始 CSV 路径和逐样本时长保存在各工况 case.json。", "",
        "| 工况 | 修复前 P50/P95 | 修复后 P50/P95 | 样本数 | Blocks 前/后 | 后/前 P50 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for tag in normal + boundary:
        after = read("after", tag)
        before_path = root / "before" / tag / "case.json"
        if before_path.is_file():
            before = read("before", tag)
            assert before["input"] == after["input"], (tag, "input hash")
            assert before["state"] == after["state"], (tag, "public state hash")
            assert len(before["samples"]) == len(after["samples"]), tag
            if before["blocks"] != after["blocks"]:
                raise AssertionError(f"{tag}: launch grid changed from {before['blocks']} to {after['blocks']}")
            left = f"{before['p50']:.3f}/{before['p95']:.3f}"
            blocks = f"{before['blocks']}/{after['blocks']}"
            ratio = f"{after['p50'] / before['p50']:.4f}"
        else:
            assert tag in boundary, tag
            left, blocks, ratio = "—", f"—/{after['blocks']}", "—"
        if tag in boundary:
            # A wide boundary test only exercises the new guard on the 4-AIV path.
            assert after["blocks"] == 4 * int((root / "batch.txt").read_text()), (tag, after["blocks"])
        right = f"{after['p50']:.3f}/{after['p95']:.3f}"
        lines.append(f"| {tag} | {left} | {right} | {len(after['samples'])} | {blocks} | {ratio} |")
    report = "\n".join(lines) + "\n"
    (root / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
