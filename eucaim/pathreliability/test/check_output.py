"""
check_output.py
===============
Compares the outputs of a run on example_input/ds-1 with example_output/.

    python check_output.py OUTPUT_DIR

The run is deterministic: its splits, folds and bootstrap draws have fixed seeds. The
numbers may still differ in their last digits between processors and builds of the
numerical libraries, so they are compared with a tolerance (absolute 1e-4, relative
1e-3). The path of the input dataset (data.source) and the tool version are not
compared. Exit code 0 when the outputs match.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXPECTED = os.path.join(HERE, "example_output")
IGNORED = {"/data/source", "/tool_version"}
FILES = ("report.json", "report.html", "gate.json", "gate.npz")


def compare(expected, found, path="") -> list[str]:
    if path in IGNORED:
        return []
    if isinstance(expected, dict) and isinstance(found, dict):
        problems = [f"{path}/{k}: missing" for k in expected if k not in found]
        problems += [f"{path}/{k}: unexpected" for k in found if k not in expected]
        for k in expected.keys() & found.keys():
            problems += compare(expected[k], found[k], f"{path}/{k}")
        return problems
    if isinstance(expected, list) and isinstance(found, list):
        if len(expected) != len(found):
            return [f"{path}: {len(found)} items, expected {len(expected)}"]
        return [p for i, (e, f) in enumerate(zip(expected, found))
                for p in compare(e, f, f"{path}[{i}]")]
    if isinstance(expected, (int, float)) and isinstance(found, (int, float)) \
            and not isinstance(expected, bool):
        if math.isclose(expected, found, rel_tol=1e-3, abs_tol=1e-4):
            return []
        return [f"{path}: {found}, expected {expected}"]
    return [] if expected == found else [f"{path}: {found!r}, expected {expected!r}"]


def main(out_dir: str) -> int:
    missing = [f for f in FILES if not os.path.exists(os.path.join(out_dir, f))]
    if missing:
        print("missing outputs:", ", ".join(missing))
        return 1
    with open(os.path.join(EXPECTED, "report.json")) as f:
        expected = json.load(f)
    with open(os.path.join(out_dir, "report.json")) as f:
        found = json.load(f)
    problems = compare(expected, found)
    for p in problems:
        print(p)
    print(f"{len(problems)} differences from the expected report")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
