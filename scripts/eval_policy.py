"""Unified seeded evaluator for no-op, script, random, and LM policies.

Generation runs sequentially on the GPU; evaluation is dispatched across a pool
of Factorio workers via ThreadPoolExecutor.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(__file__))
from action_layer import build_object_index  # noqa: E402
from action_layer import SCAFFOLDING_CHOICES  # noqa: E402
from config import MODEL_ID  # noqa: E402
from grpo_env import ACTION_LAYER_CHOICES, FactorioGRPOEnv, parse_seed_range  # noqa: E402
from harness import cmd_json  # noqa: E402
from oracles import get_oracle, repair_semantic_actions  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def snapshot_state(env: FactorioGRPOEnv, seed: int, worker_idx: int = 0) -> tuple[dict[str, Any], dict[str, Any], str]:
    env.reset_seed(seed, worker_idx=worker_idx)
    client = env._client_for(worker_idx)
    state = cmd_json(client, "/trial_state")
    stats = cmd_json(client, "/trial_stats")
    debug = cmd_json(client, "/trial_debug") if env.action_layer == "object_json" and env.object_diagnostics else None
    prompt = env.make_prompt_from_state(state, float(stats["green_per_min"]), debug=debug)
    return state, stats, prompt


def random_completion_object_json(state: dict[str, Any], rng: random.Random) -> str:
    plans: list[list[dict[str, Any]]] = [[]]
    repairs = repair_semantic_actions(state)
    if repairs:
        plans.append(repairs[:5])

    index = build_object_index(state)
    assemblers = [obj for obj in index["objects"] if obj.get("type") == "assembling-machine"]
    inserters = [obj for obj in index["objects"] if obj.get("type") == "inserter"]
    if assemblers:
        asm = assemblers[0]
        machine = rng.choice(["assembling-machine-2", "assembling-machine-3"])
        plans.append([{"op": "replace", "target": asm["id"], "with": machine, "recipe": "logistic-science-pack"}])
        plans.append([{"op": "set_recipe", "target": asm["id"], "recipe": "logistic-science-pack"}])
    if inserters:
        ins = rng.choice(inserters)
        plans.append([{"op": "replace", "target": ins["id"], "with": "fast-inserter"}])

    actions = rng.choice(plans)[:5]
    return json.dumps(actions, separators=(",", ":")) + "\n"


def load_lm(args: argparse.Namespace):
    from policy import GenCfg, LM  # noqa: WPS433

    import torch  # noqa: WPS433

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_available() else torch.float32
    lm = LM(
        model_id=args.model_id,
        dtype=dtype,
        device=device,
        adapter_path=args.adapter,
        seed=args.gen_seed,
    )
    cfg = GenCfg(
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
    )
    return lm, cfg


def set_effective_seed(seed: int) -> None:
    from transformers import set_seed  # noqa: WPS433

    import torch  # noqa: WPS433

    set_seed(seed)
    torch.manual_seed(seed)


def effective_gen_seed(base_seed: int, scenario_seed: int, sample_idx: int) -> int:
    return int(base_seed) + int(scenario_seed) * 1009 + int(sample_idx)


def generate_completion(
    args: argparse.Namespace,
    env: FactorioGRPOEnv,
    lm,
    cfg,
    seed: int,
    sample_idx: int,
) -> tuple[str, float, int | None]:
    t0 = time.time()
    if args.policy_type == "noop":
        return "/trial_done\n", time.time() - t0, None

    if args.policy_type == "script":
        if not args.script:
            raise ValueError("--script is required for --policy_type script")
        state, _, _ = snapshot_state(env, seed)
        return get_oracle(args.script, action_layer=args.action_layer)(state), time.time() - t0, None

    if args.policy_type == "random":
        state, _, _ = snapshot_state(env, seed)
        rng = random.Random(effective_gen_seed(args.gen_seed, seed, sample_idx))
        return random_completion_object_json(state, rng), time.time() - t0, None

    if args.policy_type == "lm":
        eff_seed = effective_gen_seed(args.gen_seed, seed, sample_idx)
        set_effective_seed(eff_seed)
        prompt = env.make_prompt(seed)
        completion = lm.complete(prompt, cfg, n=1)[0]
        return completion, time.time() - t0, eff_seed

    raise ValueError(f"unknown policy type: {args.policy_type}")


def add_eval_metadata(
    row: dict[str, Any],
    args: argparse.Namespace,
    seed: int,
    sample_idx: int,
    gen_seconds: float,
    eff_seed: int | None,
) -> dict[str, Any]:
    row.update({
        "policy_id": args.policy_id,
        "policy_type": args.policy_type,
        "sample_idx": sample_idx,
        "model_id": args.model_id if args.policy_type == "lm" else None,
        "adapter": str(args.adapter) if args.adapter is not None else None,
        "script": args.script if args.policy_type == "script" else None,
        "temperature": args.temperature if args.policy_type == "lm" else None,
        "top_p": args.top_p if args.policy_type == "lm" else None,
        "max_new_tokens": args.max_new_tokens if args.policy_type == "lm" else None,
        "gen_seed": args.gen_seed,
        "effective_gen_seed": eff_seed,
        "gen_seconds": gen_seconds,
        "prompt_version": row.get("prompt_version"),
        "action_layer": args.action_layer,
        "action_layer_version": row.get("action_layer_version"),
        "object_diagnostics": args.object_diagnostics,
        "parser_mode": args.parser_mode,
        "reward_horizon_ticks": args.k_ticks,
        "eval_seed": seed,
    })
    return row


def write_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy_id", required=True)
    ap.add_argument("--policy_type", required=True, choices=["noop", "script", "lm", "random"])
    ap.add_argument("--script", default=None, help="oracle script name for --policy_type script")
    ap.add_argument("--adapter", type=Path, default=None, help="LoRA adapter for --policy_type lm")
    ap.add_argument("--seeds", required=True, help="inclusive range a:b or comma list")
    ap.add_argument("--samples_per_seed", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=1.1)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new_tokens", type=int, default=192)
    ap.add_argument("--gen_seed", type=int, default=9300)
    ap.add_argument("--model_id", default=MODEL_ID)
    ap.add_argument("--device", default=None, help="cuda, cpu, or leave unset for auto")
    ap.add_argument("--k_ticks", type=int, default=3 * 60 * 60)
    ap.add_argument("--speed", type=float, default=64.0)
    ap.add_argument("--parser_mode", choices=["forgiving", "strict"], default="forgiving")
    ap.add_argument("--action_layer", choices=ACTION_LAYER_CHOICES, default="object_json")
    ap.add_argument("--object_diagnostics", choices=["on", "off"], default="on")
    ap.add_argument("--scaffolding", choices=SCAFFOLDING_CHOICES, default="full")
    ap.add_argument("--n_workers", type=int, default=4, help="parallel Factorio workers for evaluation")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    if args.samples_per_seed < 1:
        raise ValueError("--samples_per_seed must be >= 1")
    if args.policy_type == "script" and not args.script:
        raise ValueError("--script is required for --policy_type script")

    seeds = parse_seed_range(args.seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not args.append:
        args.out.write_text("")

    lm = cfg = None
    if args.policy_type == "lm":
        lm, cfg = load_lm(args)

    n_workers = max(1, args.n_workers)
    env = FactorioGRPOEnv(
        k_ticks=args.k_ticks,
        speed=args.speed,
        parser_mode=args.parser_mode,
        action_layer=args.action_layer,
        object_diagnostics=args.object_diagnostics == "on",
        scaffolding=args.scaffolding,
        n_workers=n_workers,
    )
    pairs = [(seed, s) for seed in seeds for s in range(args.samples_per_seed)]
    executor = ThreadPoolExecutor(max_workers=n_workers)
    try:
        env.start()
        ports = [w.server.rcon_port for w in env.pool.workers]
        print(f"[eval] workers on rcon ports {ports}", flush=True)
        print(f"[eval] writing -> {args.out}", flush=True)

        batch: list[tuple[int, int, str, float, int | None]] = []

        def flush_batch():
            if not batch:
                return
            indexed = list(enumerate(batch))
            futures = {
                i: executor.submit(env.evaluate_completion, seed, completion, i % n_workers)
                for i, (seed, _, completion, _, _) in indexed
            }
            for i, (seed, sample_idx, _completion, gen_seconds, eff_seed) in indexed:
                row = futures[i].result()
                row = add_eval_metadata(row, args, seed, sample_idx, gen_seconds, eff_seed)
                write_jsonl(args.out, row)
                cls = row.get("classification") or {}
                print(
                    f"[eval] policy={args.policy_id} seed={seed} sample={sample_idx} worker={i % n_workers} "
                    f"reward={row['green_per_min']:.2f} actions={row['n_actions']} "
                    f"ok={row['n_ok']} fail={row['n_fail']} label={cls.get('label')}",
                    flush=True,
                )
            batch.clear()

        for seed, sample_idx in pairs:
            completion, gen_seconds, eff_seed = generate_completion(args, env, lm, cfg, seed, sample_idx)
            batch.append((seed, sample_idx, completion, gen_seconds, eff_seed))
            if len(batch) >= n_workers:
                flush_batch()
        flush_batch()
    finally:
        executor.shutdown(wait=True)
        env.close()


if __name__ == "__main__":
    main()
