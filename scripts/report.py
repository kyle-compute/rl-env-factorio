"""Shared helpers for evaluation report scripts.

Provides `load(path)` and `stats_row(rows)` for JSONL eval logs, plus a
self-contained `grpo_report(run_dir)` summary used by `python scripts/report.py
--run <dir>` to scan a directory of eval logs without any positional arguments.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def mean(xs: list[float]) -> float:
    return statistics.mean(xs) if xs else 0.0


def label(row: dict) -> str:
    cls = row.get("classification") or {}
    return str(cls.get("label") or "unknown")


def stats_row(rows: list[dict]) -> dict:
    rs = [r["green_per_min"] for r in rows]
    n = len(rs)
    mu = mean(rs)
    sd = statistics.stdev(rs) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    rs_sorted = sorted(rs)
    labels = [label(r) for r in rows]
    ok_rates = [r.get("n_ok", 0) / max(r.get("n_ok", 0) + r.get("n_fail", 0), 1) for r in rows]
    collisions = [float((r.get("classification") or {}).get("collision_rate") or 0.0) for r in rows]
    return {
        "n": n,
        "rewards": rs,
        "mean": mu,
        "stdev": sd,
        "se": se,
        "median": rs_sorted[n // 2] if n else 0.0,
        "min": rs_sorted[0] if n else 0.0,
        "max": rs_sorted[-1] if n else 0.0,
        "pct_hit7": sum(1 for r in rs if r >= 7) / n * 100 if n else 0.0,
        "pct_hit12": sum(1 for r in rs if r >= 12) / n * 100 if n else 0.0,
        "pct_gt13": sum(1 for r in rs if r > 13) / n * 100 if n else 0.0,
        "avg_actions": mean([r.get("n_actions", 0) for r in rows]),
        "avg_ok": mean([r.get("n_ok", 0) for r in rows]),
        "avg_fail": mean([r.get("n_fail", 0) for r in rows]),
        "ok_rate": mean(ok_rates),
        "collision_rate": mean(collisions),
        "broken_rate": sum(1 for x in labels if x == "broken") / n * 100 if n else 0.0,
        "noop_rate": sum(1 for x in labels if x == "no_op") / n * 100 if n else 0.0,
        "am3_rate": sum(1 for x in labels if x in {"am3", "multi_am3"}) / n * 100 if n else 0.0,
    }


def _policy_label(rows: list[dict]) -> str:
    policy_ids = sorted({str(r.get("policy_id")) for r in rows if r.get("policy_id") is not None})
    if len(policy_ids) == 1:
        return policy_ids[0]
    if len(policy_ids) > 1:
        return "mixed"
    return "-"


def grpo_report(run_dir: Path) -> None:
    files = sorted(run_dir.glob("*.jsonl"))
    if not files:
        print(f"No JSONL files found in {run_dir}")
        return

    width = 128
    print("=" * width)
    print(f"JSONL ROLLOUT SUMMARY: {run_dir}")
    print("=" * width)
    print(
        f"{'file':<32} {'policy':<22} {'n':>4} {'mean':>6} {'±95CI':>7} {'med':>6} {'min':>6} {'max':>6} "
        f"{'>=7':>6} {'>=12':>6} {'>13':>6} {'act':>5} {'ok':>6} {'coll':>6} "
        f"{'broken':>7} {'noop':>6} {'am3':>6}"
    )

    all_rows: list[dict] = []
    for path in files:
        rows = load(path)
        if not rows:
            continue
        all_rows.extend(rows)
        s = stats_row(rows)
        policy = _policy_label(rows)
        print(
            f"{path.name:<32} {policy:<22} {s['n']:>4d} {s['mean']:>6.2f} ±{1.96*s['se']:>5.2f} "
            f"{s['median']:>6.1f} {s['min']:>6.1f} {s['max']:>6.1f} "
            f"{s['pct_hit7']:>5.0f}% {s['pct_hit12']:>5.0f}% {s['pct_gt13']:>5.0f}% "
            f"{s['avg_actions']:>5.1f} {s['ok_rate']:>5.0%} {s['collision_rate']:>5.0%} "
            f"{s['broken_rate']:>6.0f}% {s['noop_rate']:>5.0f}% {s['am3_rate']:>5.0f}%"
        )

    if all_rows:
        s = stats_row(all_rows)
        print("-" * width)
        print(
            f"{'ALL':<32} {'mixed':<22} {s['n']:>4d} {s['mean']:>6.2f} ±{1.96*s['se']:>5.2f} "
            f"{s['median']:>6.1f} {s['min']:>6.1f} {s['max']:>6.1f} "
            f"{s['pct_hit7']:>5.0f}% {s['pct_hit12']:>5.0f}% {s['pct_gt13']:>5.0f}% "
            f"{s['avg_actions']:>5.1f} {s['ok_rate']:>5.0%} {s['collision_rate']:>5.0%} "
            f"{s['broken_rate']:>6.0f}% {s['noop_rate']:>5.0f}% {s['am3_rate']:>5.0f}%"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=None, help="summarize JSONL files in this directory")
    args = ap.parse_args()
    if args.run is not None:
        grpo_report(args.run)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
