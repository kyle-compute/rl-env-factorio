"""Research-grade report for explicitly ordered held-out policy evals."""
from __future__ import annotations

import argparse
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import load, stats_row  # noqa: E402


def parse_binding(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("expected ID=PATH")
    name, path = text.split("=", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError("policy/oracle ID cannot be empty")
    return name, Path(path)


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
    out: set[tuple[int, int]] = set()
    for row in rows:
        cls = row.get("classification") or {}
        if cls.get("label") == "broken":
            out.add(row_key(row))
    return out


def paired_deltas_keyed(before: list[dict], after: list[dict], keep: set[tuple[int, int]]) -> list[float]:
    a = keyed_rewards(before)
    b = keyed_rewards(after)
    keys = sorted((set(a) & set(b)) & keep)
    return [b[key] - a[key] for key in keys]


def bootstrap_ci(values: list[float], *, rounds: int = 5000, seed: int = 0) -> tuple[float, float]:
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
    lo = means[int(0.025 * rounds)]
    hi = means[min(rounds - 1, int(0.975 * rounds))]
    return lo, hi


def mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def stable_seed(text: str) -> int:
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(text)) & 0xFFFFFFFF


def load_bound_rows(bindings: list[tuple[str, Path]]) -> list[tuple[str, Path, list[dict]]]:
    loaded = []
    for name, path in bindings:
        if not path.exists():
            raise FileNotFoundError(path)
        rows = load(path)
        if not rows:
            raise ValueError(f"{path} has no rows")
        loaded.append((name, path, rows))
    return loaded


def print_policy_table(policies: list[tuple[str, Path, list[dict]]]) -> None:
    print("=" * 126)
    print("POLICY EVALS")
    print("=" * 126)
    print(
        f"{'policy':<16} {'file':<34} {'n':>4} {'mean':>7} {'±95CI':>8} {'med':>6} "
        f"{'min':>6} {'max':>6} {'>=7':>6} {'>=12':>6} {'>13':>6} "
        f"{'act':>5} {'ok':>6} {'broken':>7} {'noop':>6} {'am3':>6}"
    )
    for name, path, rows in policies:
        s = stats_row(rows)
        print(
            f"{name:<16} {path.name:<34} {s['n']:>4d} {s['mean']:>7.2f} ±{1.96*s['se']:>6.2f} "
            f"{s['median']:>6.1f} {s['min']:>6.1f} {s['max']:>6.1f} "
            f"{s['pct_hit7']:>5.0f}% {s['pct_hit12']:>5.0f}% {s['pct_gt13']:>5.0f}% "
            f"{s['avg_actions']:>5.1f} {s['ok_rate']:>5.0%} {s['broken_rate']:>6.0f}% "
            f"{s['noop_rate']:>5.0f}% {s['am3_rate']:>5.0f}%"
        )


def _unique_values(rows: list[dict], key: str) -> str:
    values = sorted({str(row.get(key)) for row in rows if row.get(key) is not None})
    if not values:
        return "-"
    return values[0] if len(values) == 1 else "mixed:" + ",".join(values)


def print_metadata(bindings: list[tuple[str, Path, list[dict]]], title: str) -> None:
    if not bindings:
        return
    print()
    print("=" * 126)
    print(title)
    print("=" * 126)
    print(f"{'id':<16} {'action_layer':<16} {'action_layer_version':<22} {'parser_mode':<14} {'prompt_version':<36}")
    for name, _, rows in bindings:
        print(
            f"{name:<16} {_unique_values(rows, 'action_layer'):<16} "
            f"{_unique_values(rows, 'action_layer_version'):<22} "
            f"{_unique_values(rows, 'parser_mode'):<14} {_unique_values(rows, 'prompt_version'):<36}"
        )


def print_paired_deltas(policies: list[tuple[str, Path, list[dict]]], rounds: int) -> list[tuple[str, str, float, tuple[float, float], int]]:
    print()
    print("=" * 126)
    print("PAIRED DELTAS")
    print("=" * 126)
    print("Valid only when the policy files are held-out evals over the same seed/sample keys.")
    print(f"{'comparison':<24} {'paired_n':>8} {'mean_delta':>12} {'bootstrap_95CI':>24}")
    deltas = []
    for idx in range(1, len(policies)):
        prev_name, _, prev_rows = policies[idx - 1]
        name, _, rows = policies[idx]
        values = paired_deltas(prev_rows, rows)
        ci = bootstrap_ci(values, rounds=rounds, seed=idx)
        delta = mean(values)
        deltas.append((prev_name, name, delta, ci, len(values)))
        print(f"{prev_name + '->' + name:<24} {len(values):>8d} {delta:>+12.3f} [{ci[0]:>+7.3f}, {ci[1]:>+7.3f}]")
    return deltas


def print_main_criterion(policies: list[tuple[str, Path, list[dict]]], step_deltas: list[tuple[str, str, float, tuple[float, float], int]], rounds: int) -> None:
    if len(policies) < 2 or not step_deltas:
        return
    first_name, _, first_rows = policies[0]
    last_name, _, last_rows = policies[-1]
    cumulative_values = paired_deltas(first_rows, last_rows)
    cumulative = mean(cumulative_values)
    cumulative_ci = bootstrap_ci(cumulative_values, rounds=rounds, seed=999)
    max_step = max(delta for _, _, delta, _, _ in step_deltas)
    print()
    print("=" * 126)
    print("MAIN CRITERION")
    print("=" * 126)
    print("Criterion: held-out cumulative gain must exceed the largest single-step held-out gain.")
    print(f"cumulative {first_name}->{last_name}: {cumulative:+.3f} [{cumulative_ci[0]:+.3f}, {cumulative_ci[1]:+.3f}] paired_n={len(cumulative_values)}")
    print(f"max single-step gain: {max_step:+.3f}")
    print(f"criterion cumulative > max_step: {'PASS' if cumulative > max_step + 1e-6 else 'MISS'}")


def print_broken_conditioned(policies: list[tuple[str, Path, list[dict]]], rounds: int) -> None:
    """Restrict paired comparison to (seed, sample_idx) keys where the first policy was NOT broken.

    Tests whether the cumulative gain survives when we exclude the trivial "stop emitting destructive JSON"
    cases. If pi0->piT remains significantly positive on non-broken-pi0 rollouts, the policy improvement
    is doing more than just reducing destructive outputs.
    """
    if len(policies) < 2:
        return
    first_name, _, first_rows = policies[0]
    last_name, _, last_rows = policies[-1]
    a_keys = {row_key(r) for r in first_rows}
    b_keys = {row_key(r) for r in last_rows}
    bad = broken_keys(first_rows)
    keep = (a_keys & b_keys) - bad
    n_total = len(a_keys & b_keys)
    n_broken_excluded = len(bad & a_keys & b_keys)
    print()
    print("=" * 126)
    print(f"BROKEN-CONDITIONED DELTA  ({first_name} not-broken subset; {n_broken_excluded}/{n_total} keys excluded)")
    print("=" * 126)
    print("Tests whether cumulative gain survives after excluding rollouts where the baseline emitted destructive JSON.")
    print(f"{'comparison':<24} {'paired_n':>8} {'mean_delta':>12} {'bootstrap_95CI':>24}")
    for idx in range(1, len(policies)):
        prev_name, _, prev_rows = policies[idx - 1]
        name, _, rows = policies[idx]
        values = paired_deltas_keyed(prev_rows, rows, keep)
        ci = bootstrap_ci(values, rounds=rounds, seed=stable_seed("brk:" + prev_name + "->" + name))
        print(f"{prev_name + '->' + name:<24} {len(values):>8d} {mean(values):>+12.3f} [{ci[0]:>+7.3f}, {ci[1]:>+7.3f}]")
    cum_values = paired_deltas_keyed(first_rows, last_rows, keep)
    cum_ci = bootstrap_ci(cum_values, rounds=rounds, seed=stable_seed("brk:cum:" + first_name + "->" + last_name))
    print(f"{first_name + '->' + last_name + ' (cum)':<24} {len(cum_values):>8d} {mean(cum_values):>+12.3f} [{cum_ci[0]:>+7.3f}, {cum_ci[1]:>+7.3f}]")


def print_oracle_regret(policies: list[tuple[str, Path, list[dict]]], oracles: list[tuple[str, Path, list[dict]]], rounds: int) -> None:
    if not oracles:
        return
    print()
    print("=" * 126)
    print("ORACLE REGRET")
    print("=" * 126)
    print(f"{'policy':<16} {'oracle':<16} {'paired_n':>8} {'mean_oracle_minus_policy':>26} {'bootstrap_95CI':>24}")
    for policy_name, _, policy_rows in policies:
        for oracle_name, _, oracle_rows in oracles:
            values = paired_deltas(policy_rows, oracle_rows)
            ci = bootstrap_ci(values, rounds=rounds, seed=stable_seed(policy_name + "->" + oracle_name))
            print(f"{policy_name:<16} {oracle_name:<16} {len(values):>8d} {mean(values):>+26.3f} [{ci[0]:>+7.3f}, {ci[1]:>+7.3f}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", action="append", type=parse_binding, required=True, help="ordered policy eval as ID=PATH")
    ap.add_argument("--oracle", action="append", type=parse_binding, default=[], help="oracle eval as ID=PATH")
    ap.add_argument("--bootstrap_rounds", type=int, default=5000)
    args = ap.parse_args()

    policies = load_bound_rows(args.policy)
    oracles = load_bound_rows(args.oracle)
    print_policy_table(policies)
    print_metadata(policies, "POLICY METADATA")
    print_metadata(oracles, "ORACLE METADATA")
    step_deltas = print_paired_deltas(policies, args.bootstrap_rounds)
    print_main_criterion(policies, step_deltas, args.bootstrap_rounds)
    print_broken_conditioned(policies, args.bootstrap_rounds)
    print_oracle_regret(policies, oracles, args.bootstrap_rounds)


if __name__ == "__main__":
    main()
