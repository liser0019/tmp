"""Apply the same uncached status writes to both SparseKvPlan test variants."""

import argparse
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("role", choices=("before", "after"))
    args = parser.parse_args()

    source = args.source.read_text()
    expected = 7 if args.role == "before" else 6
    status_store = re.compile(r"(?m)^([ \t]*)errors\[([^\]\n]+)\] = ([^;\n]+);$")

    def bypass_dcache(match):
        indent, index, value = match.groups()
        write = f"{indent}AscendC::WriteGmByPassDCache<int32_t>(errors + {index}, {value});"
        if value == "-1":
            # Complete any earlier OK write before publishing the rejection.
            return f"{indent}AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();\n{write}"
        return write

    updated, count = status_store.subn(bypass_dcache, source)
    if count != expected or re.search(r"(?m)^[ \t]*errors\[[^\]\n]+\][ \t]*=", updated):
        raise SystemExit(f"{args.role}: expected {expected} status stores, found {count}")

    include = '#include "basic_api/kernel_operator_scalar_intf.h"\n'
    if include not in updated:
        first_include = updated.index("#include ")
        updated = updated[:first_include] + include + updated[first_include:]
    args.source.write_text(updated)


if __name__ == "__main__":
    main()
