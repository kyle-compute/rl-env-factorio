"""Check seeded train/eval splits for duplicate Factorio layout signatures."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(__file__))
from grpo_env import FactorioGRPOEnv, parse_seed_range  # noqa: E402
from harness import cmd_json  # noqa: E402


def layout_signature(state: dict[str, Any]) -> dict[str, Any]:
    entities = []
    for entity in state.get("entities", []):
        entities.append({
            "name": entity.get("name"),
            "type": entity.get("type"),
            "x": float(entity.get("x", 0)),
            "y": float(entity.get("y", 0)),
            "dir": int(entity.get("dir", 0)),
            "recipe": entity.get("recipe"),
        })
    entities.sort(key=lambda e: (e["x"], e["y"], e["name"], e["dir"], e.get("recipe") or ""))
    return {"entities": entities}


def layout_metadata(state: dict[str, Any], seed: int) -> dict[str, Any]:
    return {
        "seed": seed,
        "layout_id": state.get("layout_id"),
        "variant": state.get("variant"),
        "scenario": state.get("scenario"),
        "dx": state.get("dx"),
        "dy": state.get("dy"),
        "x_idx": state.get("x_idx"),
        "y_idx": state.get("y_idx"),
        "source_y": state.get("source_y"),
    }


def signature_key(signature: dict[str, Any]) -> str:
    return json.dumps(signature, sort_keys=True)


def collect_signatures(env: FactorioGRPOEnv, seeds: list[int], label: str) -> dict[str, dict[str, Any]]:
    assert env.client is not None
    by_key: dict[str, dict[str, Any]] = {}
    for idx, seed in enumerate(seeds, start=1):
        env.reset_seed(seed)
        state = cmd_json(env.client, "/trial_state")
        sig = layout_signature(state)
        key = signature_key(sig)
        record = by_key.setdefault(key, {"signature": sig, "seeds": [], "examples": []})
        record["seeds"].append(seed)
        if len(record["examples"]) < 3:
            record["examples"].append(layout_metadata(state, seed))
        if idx % 25 == 0 or idx == len(seeds):
            print(f"[{label}] checked {idx}/{len(seeds)} seeds", flush=True)
    return by_key


def write_report(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="inclusive range a:b or comma list")
    ap.add_argument("--eval", required=True, help="inclusive range a:b or comma list")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--allow_overlaps", action="store_true")
    args = ap.parse_args()

    train_seeds = parse_seed_range(args.train)
    eval_seeds = parse_seed_range(args.eval)

    with FactorioGRPOEnv() as env:
        print(f"[splits] server log -> {env.server.log_path}", flush=True)
        train = collect_signatures(env, train_seeds, "train")
        eval_ = collect_signatures(env, eval_seeds, "eval")

    overlap_keys = sorted(set(train) & set(eval_))
    overlaps = []
    for key in overlap_keys:
        overlaps.append({
            "train_seeds": train[key]["seeds"],
            "eval_seeds": eval_[key]["seeds"],
            "train_examples": train[key]["examples"],
            "eval_examples": eval_[key]["examples"],
            "signature": train[key]["signature"],
        })

    report = {
        "train_seed_count": len(train_seeds),
        "eval_seed_count": len(eval_seeds),
        "train_unique_layouts": len(train),
        "eval_unique_layouts": len(eval_),
        "overlap_count": len(overlaps),
        "overlaps": overlaps,
    }

    print(
        "[splits] "
        f"train_unique={len(train)}/{len(train_seeds)} "
        f"eval_unique={len(eval_)}/{len(eval_seeds)} "
        f"overlaps={len(overlaps)}",
        flush=True,
    )
    for overlap in overlaps[:10]:
        train_ex = overlap["train_examples"][0]
        eval_ex = overlap["eval_examples"][0]
        print(
            "[overlap] "
            f"train_scenario={train_ex.get('scenario')} train_offset=({train_ex.get('dx')},{train_ex.get('dy')}) "
            f"eval_scenario={eval_ex.get('scenario')} eval_offset=({eval_ex.get('dx')},{eval_ex.get('dy')}) "
            f"train={overlap['train_seeds']} eval={overlap['eval_seeds']}",
            flush=True,
        )

    if args.out is not None:
        write_report(args.out, report)
        print(f"[splits] wrote {args.out}", flush=True)

    if overlaps and not args.allow_overlaps:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
