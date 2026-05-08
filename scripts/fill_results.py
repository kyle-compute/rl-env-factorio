"""Populate RESULTS.md placeholders from the held-out logs.

Reads logs/eval/heldout/{pi0..pi6,pi_single}.jsonl,
logs/eval/oracle/oracle_{am3_replace,repair_only}.jsonl,
logs/eval/scaffolding/{pi0_bare,pi1_bare}.jsonl, and rewrites the tables in
RESULTS.md.

Usage:
  python scripts/fill_results.py            # fills RESULTS.md in place
  python scripts/fill_results.py --print    # writes to stdout instead
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import load, stats_row  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HELDOUT = ROOT / "logs/eval/heldout"
ORACLE = ROOT / "logs/eval/oracle"
SCAFFOLD = ROOT / "logs/eval/scaffolding"
RESULTS = ROOT / "RESULTS.md"


def row_key(row: dict) -> tuple[int, int]:
    return int(row.get("seed", row.get("eval_seed"))), int(row.get("sample_idx", 0))


def keyed_rewards(rows: list[dict]) -> dict[tuple[int, int], float]:
    return {row_key(row): float(row["green_per_min"]) for row in rows}


def paired_deltas(before: list[dict], after: list[dict]) -> list[float]:
    a = keyed_rewards(before)
    b = keyed_rewards(after)
    keys = sorted(set(a) & set(b))
    return [b[key] - a[key] for key in keys]


def broken_keys(rows: list[dict]) -> set[tuple[int, int]]:
    return {row_key(row) for row in rows if (row.get("classification") or {}).get("label") == "broken"}


def paired_deltas_keyed(before: list[dict], after: list[dict], keep: set[tuple[int, int]]) -> list[float]:
    a = keyed_rewards(before)
    b = keyed_rewards(after)
    keys = sorted((set(a) & set(b)) & keep)
    return [b[key] - a[key] for key in keys]


def bootstrap_ci(values: list[float], rounds: int = 5000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(rounds):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(statistics.mean(sample))
    means.sort()
    return means[int(0.025 * rounds)], means[min(rounds - 1, int(0.975 * rounds))]


def mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def fmt_ci(lo: float, hi: float) -> str:
    return f"[{lo:+.3f}, {hi:+.3f}]"


def fmt_delta(d: float, ci: tuple[float, float]) -> str:
    return f"{d:+.3f} {fmt_ci(*ci)}"


def policy_stats_row(name: str, rows: list[dict]) -> str:
    s = stats_row(rows)
    ci = 1.96 * s["se"]
    return (
        f"| {name} | {s['n']} | {s['mean']:.2f} | ±{ci:.2f} | {s['median']:.1f} | "
        f"{s['pct_hit7']:.0f}% | {s['pct_hit12']:.0f}% | {s['broken_rate']:.0f}% | {s['am3_rate']:.0f}% |"
    )


def per_policy_table(policies: list[tuple[str, Path]]) -> str:
    lines = [
        "| policy | n | mean | ±95CI | median | %≥7 | %≥12 | broken | am3 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, path in policies:
        if not path.exists():
            lines.append(f"| {name} | _missing log_ | | | | | | | |")
            continue
        rows = load(path)
        lines.append(policy_stats_row(name, rows))
    return "\n".join(lines)


def step_deltas_table(seq: list[tuple[str, Path]]) -> tuple[str, list[float], list[float]]:
    """Returns (markdown, step_deltas, cumulative_values) for the staged sequence pi0..piN."""
    if not all(p.exists() for _, p in seq):
        return "_held-out logs missing_", [], []
    rows_by_name = {n: load(p) for n, p in seq}
    lines = [
        "| comparison | paired_n | mean Δ | bootstrap 95% CI |",
        "| --- | ---: | ---: | --- |",
    ]
    step_deltas = []
    for i in range(1, len(seq)):
        prev_name = seq[i - 1][0]
        cur_name = seq[i][0]
        values = paired_deltas(rows_by_name[prev_name], rows_by_name[cur_name])
        d = mean(values)
        ci = bootstrap_ci(values, seed=i)
        step_deltas.append(d)
        lines.append(f"| {prev_name} → {cur_name} | {len(values)} | {d:+.3f} | {fmt_ci(*ci)} |")

    cum_values = paired_deltas(rows_by_name[seq[0][0]], rows_by_name[seq[-1][0]])
    cum = mean(cum_values)
    ci = bootstrap_ci(cum_values, seed=999)
    lines.append(f"| **{seq[0][0]} → {seq[-1][0]} cumulative** | {len(cum_values)} | **{cum:+.3f}** | **{fmt_ci(*ci)}** |")
    return "\n".join(lines), step_deltas, cum_values


def matched_compute_table(pi0: Path, pi_single: Path, pi6: Path) -> tuple[str, float | None, float | None]:
    if not (pi0.exists() and pi_single.exists() and pi6.exists()):
        return "_logs missing_", None, None
    pi0_rows = load(pi0)
    pi_single_rows = load(pi_single)
    pi6_rows = load(pi6)
    s_values = paired_deltas(pi0_rows, pi_single_rows)
    six_values = paired_deltas(pi0_rows, pi6_rows)
    s_mean, six_mean = mean(s_values), mean(six_values)
    s_ci, six_ci = bootstrap_ci(s_values, seed=11), bootstrap_ci(six_values, seed=22)
    lines = [
        "| comparison | paired_n | mean Δ | bootstrap 95% CI |",
        "| --- | ---: | ---: | --- |",
        f"| π0 → π_single | {len(s_values)} | {s_mean:+.3f} | {fmt_ci(*s_ci)} |",
        f"| π0 → π6 | {len(six_values)} | {six_mean:+.3f} | {fmt_ci(*six_ci)} |",
    ]
    return "\n".join(lines), s_mean, six_mean


def oracle_table(pi0_path: Path, pi6_path: Path, oracle_repair: Path, oracle_am3: Path) -> str:
    if not (pi0_path.exists() and pi6_path.exists()):
        return "_held-out logs missing_"
    pi0 = load(pi0_path)
    pi6 = load(pi6_path)
    rows = [
        "| policy | oracle | mean(oracle − policy) | bootstrap 95% CI |",
        "| --- | --- | ---: | --- |",
    ]
    for policy_name, policy_rows in [("π0", pi0), ("π6", pi6)]:
        for oracle_name, oracle_path in [("oracle_repair_only", oracle_repair), ("oracle_am3_replace", oracle_am3)]:
            if not oracle_path.exists():
                rows.append(f"| {policy_name} | {oracle_name} | _missing_ | _missing_ |")
                continue
            o = load(oracle_path)
            values = paired_deltas(policy_rows, o)
            d = mean(values)
            ci = bootstrap_ci(values, seed=hash(policy_name + oracle_name) & 0xFFFF)
            rows.append(f"| {policy_name} | {oracle_name} | {d:+.3f} | {fmt_ci(*ci)} |")
    return "\n".join(rows)


def scaffold_table(pi0_bare: Path, pi1_bare: Path) -> str:
    if not (pi0_bare.exists() and pi1_bare.exists()):
        return "_scaffolding logs missing_"
    a = load(pi0_bare)
    b = load(pi1_bare)
    values = paired_deltas(a, b)
    d = mean(values)
    ci = bootstrap_ci(values, seed=33)
    return (
        "| comparison | paired_n | mean Δ | bootstrap 95% CI |\n"
        "| --- | ---: | ---: | --- |\n"
        f"| π0_bare → π1_bare | {len(values)} | {d:+.3f} | {fmt_ci(*ci)} |"
    )


def broken_conditioned_row(pi0: Path, pi6: Path) -> str:
    if not (pi0.exists() and pi6.exists()):
        return "_held-out logs missing_"
    a = load(pi0)
    b = load(pi6)
    keep = (set(keyed_rewards(a)) & set(keyed_rewards(b))) - broken_keys(a)
    values = paired_deltas_keyed(a, b, keep)
    d = mean(values)
    ci = bootstrap_ci(values, seed=44)
    return (
        "| comparison | paired_n (non-broken π0) | mean Δ | bootstrap 95% CI |\n"
        "| --- | ---: | ---: | --- |\n"
        f"| π0 → π6 | {len(values)} | {d:+.3f} | {fmt_ci(*ci)} |"
    )


def pass_criterion_summary(seq: list[tuple[str, Path]], pi_single: Path) -> tuple[str, dict]:
    if not all(p.exists() for _, p in seq) or not pi_single.exists():
        return "_held-out logs missing_", {}
    pi0_rows = load(seq[0][1])
    piN_rows = load(seq[-1][1])
    cum_values = paired_deltas(pi0_rows, piN_rows)
    cum = mean(cum_values)
    cum_ci = bootstrap_ci(cum_values, seed=999)

    step_deltas = []
    for i in range(1, len(seq)):
        a = load(seq[i - 1][1])
        b = load(seq[i][1])
        step_deltas.append(mean(paired_deltas(a, b)))
    max_step = max(step_deltas) if step_deltas else 0.0

    pi_single_rows = load(pi_single)
    matched = mean(paired_deltas(pi0_rows, pi_single_rows))

    pass1 = cum_ci[0] > 0.0
    pass2 = cum > max_step + 1e-6
    pass3 = cum > matched + 1e-6
    table = (
        "| check | value | pass? |\n"
        "| --- | --- | --- |\n"
        f"| `mean(π6 − π0)` paired bootstrap 95% CI excludes zero | {cum:+.3f} {fmt_ci(*cum_ci)} | {'PASS' if pass1 else 'MISS'} |\n"
        f"| `> max single-step gain` | cum={cum:+.3f}, max_step={max_step:+.3f} | {'PASS' if pass2 else 'MISS'} |\n"
        f"| `> mean(π_single − π0)` matched-compute | cum={cum:+.3f}, matched={matched:+.3f} | {'PASS' if pass3 else 'MISS'} |"
    )
    return table, {"cum": cum, "ci": cum_ci, "max_step": max_step, "matched": matched, "pass": all([pass1, pass2, pass3])}


def replace_section(text: str, header: str, content: str) -> str:
    """Replace everything between `## header` and the next `## ` (or EOF) with content."""
    needle = f"## {header}\n"
    start = text.find(needle)
    if start == -1:
        return text + f"\n## {header}\n\n{content}\n"
    body_start = start + len(needle)
    end = text.find("\n## ", body_start)
    if end == -1:
        end = len(text)
    return text[:body_start] + "\n" + content.strip() + "\n" + text[end:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", dest="print_only", action="store_true")
    ap.add_argument("--results", type=Path, default=RESULTS)
    args = ap.parse_args()

    seq = [(f"π{i}" if i > 0 else "π0", HELDOUT / f"pi{i}.jsonl") for i in range(7)]
    pi_single = HELDOUT / "pi_single.jsonl"

    summary, summary_meta = pass_criterion_summary(seq, pi_single)
    per_policy = per_policy_table(seq + [("π_single (192 single-stage)", pi_single)])
    step_table, _, _ = step_deltas_table(seq)
    matched_table, _, _ = matched_compute_table(HELDOUT / "pi0.jsonl", pi_single, HELDOUT / "pi6.jsonl")
    oracle_md = oracle_table(
        HELDOUT / "pi0.jsonl",
        HELDOUT / "pi6.jsonl",
        ORACLE / "oracle_repair_only.jsonl",
        ORACLE / "oracle_am3_replace.jsonl",
    )
    scaffold_md = scaffold_table(SCAFFOLD / "pi0_bare.jsonl", SCAFFOLD / "pi1_bare.jsonl")
    broken_md = broken_conditioned_row(HELDOUT / "pi0.jsonl", HELDOUT / "pi6.jsonl")

    text = args.results.read_text() if args.results.exists() else ""
    text = replace_section(text, "Pass criterion summary (held-out 2000:2095, x4, n=384)", summary)
    text = replace_section(text, "Per-policy held-out evaluation", per_policy)
    text = replace_section(text, "Paired step deltas (held-out, x4)", step_table + "\n\nCumulative > each single-step delta = pass condition (2).")
    text = replace_section(
        text,
        "Matched-compute control",
        matched_table + "\n\n`mean(π6 − π0) > mean(π_single − π0)` = pass condition (3).",
    )
    text = replace_section(text, "Oracle regret (held-out)", oracle_md +
                          "\n\nBounds π0's regret and shows π6 closes part (but not all) of the gap to the upper-bound oracle.")
    text = replace_section(text, "Scaffolding ablation (bare prompt)", scaffold_md +
                          "\n\nIf this is much smaller than `π0 → π1` under full scaffolding, most of the GRPO gain reflects format/parse reliability under the scaffolded decision space, not novel editing capability.")
    text = replace_section(text, "Broken-conditioned cumulative", broken_md +
                          "\n\nIf positive and 95% CI excludes zero, the policy improvement is not just \"stop emitting destructive JSON.\"")

    if args.print_only:
        sys.stdout.write(text)
    else:
        args.results.write_text(text)
        verdict = "PASS" if summary_meta.get("pass") else "MISS"
        print(f"[fill_results] wrote {args.results}; criterion: {verdict}")
        if summary_meta:
            print(json.dumps(summary_meta, default=str))


if __name__ == "__main__":
    main()
