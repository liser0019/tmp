"""Report same-input SparseKvPlan timings for base, SIMT fallback and hardware fallback."""
import argparse
import json
from pathlib import Path

NORMAL = ("mtp3-cold", "mtp3-hot", "mtp7-cold", "mtp7-hot")
BOUNDARY = ("mtp7-cold-overflow", "mtp7-hot-overflow", "mtp7-length-4095", "mtp7-length-4096")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, required=True)
    args = parser.parse_args()
    lines = [
        "# ABC 三路性能对照", "",
        "单位 μs，P50/P95 取目标 SparseKvPlan 设备 Duration。",
        "原 ABC 只测常规输入。两种修复版同场比较常规和超限输入。",
        "计时前后均通过 CPU 参考、只读输入和保护区检查。各实现同工况的输入、输出和 Block Num 已比对。",
        "非法输入重试由原入口单独验证。上一轮 SIMT 修复版的 retry-b2 失败尚未解决。", "",
        "| 工况 | 原 ABC | SIMT 兜底 | 硬件兜底 | 硬件 / SIMT P50 | 样本 / Blocks |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tag in NORMAL + BOUNDARY:
        roles = ("base", "simt", "hardware") if tag in NORMAL else ("simt", "hardware")
        cases = {role: json.loads((args.output / role / tag / "case.json").read_text()) for role in roles}
        simt, hardware = cases["simt"], cases["hardware"]
        for role, case in cases.items():
            for key in ("input", "state", "blocks"):
                assert case[key] == simt[key], (tag, role, key)
            assert len(case["samples"]) == len(simt["samples"]), (tag, role, "samples")
        if tag in BOUNDARY:
            assert simt["blocks"] == args.batch * 4, (tag, simt["blocks"])
        cells = [f"{cases[role]['p50']:.3f}/{cases[role]['p95']:.3f}" if role in cases else "—"
                 for role in ("base", "simt", "hardware")]
        lines.append(f"| {tag} | {' | '.join(cells)} | {hardware['p50'] / simt['p50']:.4f} | "
                     f"{len(simt['samples'])} / {simt['blocks']} |")
    report = "\n".join(lines) + "\n"
    (args.output / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
