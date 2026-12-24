"""Success rate of evaluation files, and the comparison with a baseline on the same layouts.

    python scripts/summarize.py results/teacher.jsonl --baseline results/baseline.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pick_orange.stats import mcnemar, wilson_interval  # noqa: E402


def load(paths: list[Path]) -> list[dict]:
    return [json.loads(line) for p in paths for line in p.read_text(encoding="utf-8").splitlines()]


def describe(name: str, rows: list[dict]) -> None:
    k, n = sum(r["success"] for r in rows), len(rows)
    lo, hi = wilson_interval(k, n)
    print(f"{name}: {k}/{n} = {k / n:.1%} (95% CI {lo:.1%} to {hi:.1%})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, nargs="+")
    ap.add_argument("--baseline", type=Path, nargs="+", help="files in the same order as the results")
    a = ap.parse_args()
    rows = load(a.results)
    describe("policy", rows)
    if a.baseline:
        base = load(a.baseline)
        describe("baseline", base)
        if [(r["seed"], r["episode"]) for r in rows] != [(r["seed"], r["episode"]) for r in base]:
            raise SystemExit("the two sets of files do not hold the same layouts in the same order")
        better = sum(r["success"] and not b["success"] for r, b in zip(rows, base))
        worse = sum(b["success"] and not r["success"] for r, b in zip(rows, base))
        print(f"same layouts: only the policy {better}, only the baseline {worse}, McNemar p = {mcnemar(better, worse):.2g}")
