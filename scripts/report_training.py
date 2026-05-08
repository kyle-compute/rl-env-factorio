"""Per-stage training curves from GRPO rollout logs.

Aggregates each train_*.jsonl into per-step (group=4) and per-stage summaries:
mean reward, std, broken_rate, no_op_rate, am2_rate, am3_rate,
semantic_parse_ok_rate, collision_rate, plus within-group reward std (proxy for
GRPO advantage signal).

Each training stage is mapped to the adapter it produced and its parent by
matching `reward_log` paths in `<adapter>/grpo_run.json`. Pass `--adapters_dir`
to point at the adapters root (default: `adapters`).

Usage:
  python scripts/report_training.py logs/train/grpo/train_*.jsonl
  python scripts/report_training.py logs/train/grpo/train_*.jsonl --png curves.png
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Iterable


def load_rollouts(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def chunk(rows: list[dict], size: int) -> Iterable[list[dict]]:
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def label(row: dict) -> str:
    return ((row.get("classification") or {}).get("label")) or "unknown"


def parse_ok(row: dict) -> bool:
    return bool(row.get("semantic_parse_ok"))


def collision_rate(row: dict) -> float:
    return float((row.get("classification") or {}).get("collision_rate") or 0.0)


def discover_adapter_meta(adapters_dir: Path) -> dict[str, dict]:
    """Return {reward_log_path: {adapter, parent, scaffolding, steps}} from grpo_run.json files."""
    out: dict[str, dict] = {}
    if not adapters_dir.is_dir():
        return out
    for run_json in sorted(adapters_dir.glob("*/grpo_run.json")):
        try:
            meta = json.loads(run_json.read_text())
        except Exception:
            continue
        adapter_name = run_json.parent.name
        parent_path = meta.get("init_adapter")
        parent = Path(parent_path).name if parent_path else "pi0"
        scaffolding = meta.get("scaffolding") or "full"
        steps = int(meta.get("optimizer_steps") or 0)
        reward_log = meta.get("reward_log")
        if reward_log:
            out[str(Path(reward_log).resolve())] = {
                "adapter": adapter_name,
                "parent": parent,
                "scaffolding": scaffolding,
                "steps": steps,
            }
    return out


def adapter_meta(path: Path, rows: list[dict], discovered: dict[str, dict]) -> tuple[str, str, str, int]:
    info = discovered.get(str(path.resolve()))
    if info:
        return info["adapter"], info["parent"], info["scaffolding"], info["steps"]
    pv = (rows[0].get("prompt_version") or "?") if rows else "?"
    scaffolding = "bare" if "bare" in pv else "full"
    return ("(unknown)", "(unknown)", scaffolding, len(rows) // 4)


def stage_summary(name: str, rows: list[dict]) -> dict:
    rewards = [float(r["green_per_min"]) for r in rows]
    labels = [label(r) for r in rows]
    return {
        "stage": name,
        "rollouts": len(rows),
        "reward_mean": statistics.mean(rewards),
        "reward_std": statistics.pstdev(rewards) if len(rewards) > 1 else 0.0,
        "broken_rate": labels.count("broken") / len(rows),
        "no_op_rate": labels.count("no_op") / len(rows),
        "am2_rate": labels.count("am2") / len(rows),
        "am3_rate": (labels.count("am3") + labels.count("multi_am3")) / len(rows),
        "parse_ok_rate": sum(1 for r in rows if parse_ok(r)) / len(rows),
        "collision_rate": statistics.mean(collision_rate(r) for r in rows),
        "ge7_rate": sum(1 for x in rewards if x >= 7) / len(rows),
        "ge12_rate": sum(1 for x in rewards if x >= 12) / len(rows),
    }


def step_curve(rows: list[dict], group_size: int) -> list[dict]:
    out = []
    for step_idx, batch in enumerate(chunk(rows, group_size)):
        rewards = [float(r["green_per_min"]) for r in batch]
        labels = [label(r) for r in batch]
        out.append({
            "step": step_idx,
            "n": len(batch),
            "reward_mean": statistics.mean(rewards),
            "reward_std_within_group": statistics.pstdev(rewards) if len(batch) > 1 else 0.0,
            "broken_rate": labels.count("broken") / len(batch),
            "am3_rate": (labels.count("am3") + labels.count("multi_am3")) / len(batch),
            "parse_ok_rate": sum(1 for r in batch if parse_ok(r)) / len(batch),
        })
    return out


def ascii_sparkline(values: list[float], width: int = 50) -> str:
    if not values:
        return ""
    lo, hi = min(values), max(values)
    span = hi - lo if hi != lo else 1.0
    bars = " ▁▂▃▄▅▆▇█"
    if len(values) > width:
        step = len(values) / width
        sampled = [values[int(i * step)] for i in range(width)]
    else:
        sampled = values
    out = []
    for v in sampled:
        idx = int((v - lo) / span * (len(bars) - 1))
        out.append(bars[max(0, min(len(bars) - 1, idx))])
    return "".join(out) + f"  [{lo:.2f} ... {hi:.2f}]"


def print_adapter_mapping(paths: list[Path], discovered: dict[str, dict]) -> None:
    print("=" * 100)
    print("ADAPTER MAPPING (each training log produced one adapter)")
    print("=" * 100)
    print(f"{'train log':<32} {'adapter':<12} {'parent':<10} {'scaffolding':<12} {'steps':>6}")
    for p in paths:
        rows = load_rollouts(p)
        adapter, parent, scaffolding, steps = adapter_meta(p, rows, discovered)
        print(f"{p.stem:<32} {adapter:<12} {parent:<10} {scaffolding:<12} {steps:>6d}")
    print()


def print_report(paths: list[Path], group_size: int, adapters_dir: Path) -> list[dict]:
    discovered = discover_adapter_meta(adapters_dir)
    print_adapter_mapping(paths, discovered)

    print("=" * 100)
    print("TRAINING CURVES (per-stage summary)")
    print("=" * 100)
    print(
        f"{'stage':<32} {'adapter':<10} {'scaf':<5} {'n':>5} {'mean':>6} {'std':>5} "
        f"{'>=7':>5} {'>=12':>6} {'brk':>5} {'noop':>5} {'am2':>5} {'am3':>5} "
        f"{'parse':>6} {'coll':>6}"
    )
    summaries: list[dict] = []
    for p in paths:
        rows = load_rollouts(p)
        if not rows:
            continue
        adapter, parent, scaffolding, _ = adapter_meta(p, rows, discovered)
        s = stage_summary(p.stem, rows)
        summaries.append(s | {"path": str(p), "rows": rows, "adapter": adapter, "parent": parent, "scaffolding": scaffolding})
        print(
            f"{p.stem:<32} {adapter:<10} {scaffolding:<5} {s['rollouts']:>5d} "
            f"{s['reward_mean']:>6.2f} {s['reward_std']:>5.2f} "
            f"{s['ge7_rate']:>5.0%} {s['ge12_rate']:>6.0%} "
            f"{s['broken_rate']:>5.0%} {s['no_op_rate']:>5.0%} {s['am2_rate']:>5.0%} {s['am3_rate']:>5.0%} "
            f"{s['parse_ok_rate']:>6.0%} {s['collision_rate']:>6.1%}"
        )

    print()
    print("=" * 100)
    print(f"PER-STEP CURVES (group_size={group_size}, sparkline of stage)")
    print("Within-group reward std is the GRPO advantage-signal proxy: stages where")
    print("group-mates score similarly produce small advantages and weak gradients.")
    print("=" * 100)
    for s in summaries:
        steps = step_curve(s["rows"], group_size)
        if not steps:
            continue
        rewards = [x["reward_mean"] for x in steps]
        within = [x["reward_std_within_group"] for x in steps]
        am3 = [x["am3_rate"] for x in steps]
        broken = [x["broken_rate"] for x in steps]
        parse = [x["parse_ok_rate"] for x in steps]
        print(f"\n[{s['stage']}]  ({len(steps)} steps)  -> {s['adapter']} (parent={s['parent']}, {s['scaffolding']})")
        print(f"  reward          {ascii_sparkline(rewards)}")
        print(f"  reward_std@grp  {ascii_sparkline(within)}")
        print(f"  am3_rate        {ascii_sparkline(am3)}")
        print(f"  broken          {ascii_sparkline(broken)}")
        print(f"  parse_ok        {ascii_sparkline(parse)}")
    return summaries


def maybe_save_png(summaries: list[dict], group_size: int, png: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[png] matplotlib unavailable ({exc}); skipping", file=sys.stderr)
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    metrics = [
        ("reward_mean", "reward (green/min)"),
        ("reward_std_within_group", "within-group reward std (advantage proxy)"),
        ("broken_rate", "broken rate"),
        ("parse_ok_rate", "semantic parse OK rate"),
    ]
    cumulative = 0
    for s in summaries:
        steps = step_curve(s["rows"], group_size)
        xs = [cumulative + x["step"] for x in steps]
        legend = f"{s['adapter']} ({s['scaffolding']})"
        for (key, _label), ax in zip(metrics, axes.flat):
            ax.plot(xs, [x[key] for x in steps], label=legend, marker="o", markersize=2)
        cumulative += len(steps)
    for (_, ylabel), ax in zip(metrics, axes.flat):
        ax.set_xlabel("global step")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=120)
    print(f"[png] wrote {png}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--group_size", type=int, default=4)
    ap.add_argument("--adapters_dir", type=Path, default=Path("adapters"))
    ap.add_argument("--png", type=Path, default=None)
    args = ap.parse_args()
    summaries = print_report(args.paths, args.group_size, args.adapters_dir)
    if args.png is not None:
        maybe_save_png(summaries, args.group_size, args.png)


if __name__ == "__main__":
    main()
