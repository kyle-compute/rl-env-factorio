"""Seeded Factorio reward environment for GRPO-style training.

Owns one or more Factorio servers (a `ServerPool`) and exposes prompt/reward
calls keyed by deterministic scenario seeds. Training and evaluation share the
same parser/apply path so the interface under test matches between phases.
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(__file__))
from action_layer import (  # noqa: E402
    ACTION_LAYER_VERSION as OBJECT_ACTION_LAYER_VERSION,
    OBJECT_PROMPT_VERSION,
    OBJECT_PROMPT_VERSION_BARE,
    OBJECT_PROMPT_VERSION_NO_DIAGNOSTICS,
    SCAFFOLDING_CHOICES,
    apply_semantic_actions,
    make_object_prompt,
    parse_semantic_actions,
)
from harness import ServerPool, cmd, cmd_json, wait_for_ticks  # noqa: E402
from oracles import get_oracle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs/grpo_env"
LOG_DIR.mkdir(parents=True, exist_ok=True)
ACTION_LAYER_CHOICES = ("object_json",)


def parse_seed_range(spec: str) -> list[int]:
    if ":" in spec:
        lo, hi = spec.split(":", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in spec.split(",") if x.strip()]


def classify_rollout(actions: list[str], action_results: list[dict], final_state: dict, reward: float) -> dict:
    ents = final_state.get("entities") or []
    assemblers = [e for e in ents if e.get("type") == "assembling-machine"]
    am2 = sum(1 for e in assemblers if e.get("name") == "assembling-machine-2")
    am3 = sum(1 for e in assemblers if e.get("name") == "assembling-machine-3")

    collision = 0
    for r in action_results:
        result = r.get("result") or {}
        error = str(result.get("error") or r.get("error") or "")
        if "collision" in error:
            collision += 1

    if not actions:
        label = "no_op"
    elif reward < 1.0:
        label = "broken"
    elif am3 >= 2:
        label = "multi_am3"
    elif am3 == 1:
        label = "am3"
    elif len(assemblers) >= 2:
        label = "multi_assembler"
    elif am2 >= 1:
        label = "am2"
    else:
        label = "partial"

    return {
        "label": label,
        "n_assemblers": len(assemblers),
        "n_am2": am2,
        "n_am3": am3,
        "n_collision": collision,
        "collision_rate": collision / max(len(actions), 1),
    }


class FactorioGRPOEnv:
    def __init__(
        self,
        k_ticks: int = 3 * 60 * 60,
        speed: float = 64.0,
        log_path: Path | None = None,
        parser_mode: str = "forgiving",
        action_layer: str = "object_json",
        object_diagnostics: bool = True,
        scaffolding: str = "full",
        n_workers: int = 1,
    ):
        if action_layer not in ACTION_LAYER_CHOICES:
            raise ValueError(f"unknown action_layer {action_layer!r}; expected one of {ACTION_LAYER_CHOICES}")
        if scaffolding not in SCAFFOLDING_CHOICES:
            raise ValueError(f"unknown scaffolding {scaffolding!r}; expected one of {SCAFFOLDING_CHOICES}")
        if n_workers < 1:
            raise ValueError(f"n_workers must be >= 1; got {n_workers}")
        self.k_ticks = k_ticks
        self.speed = speed
        self.log_path = log_path
        self.parser_mode = parser_mode
        self.action_layer = action_layer
        self.object_diagnostics = object_diagnostics
        self.scaffolding = scaffolding
        self.n_workers = n_workers
        self.pool: ServerPool | None = None
        self._log_lock = threading.Lock()

    @property
    def prompt_version(self) -> str:
        if self.scaffolding == "bare":
            return OBJECT_PROMPT_VERSION_BARE
        return OBJECT_PROMPT_VERSION if self.object_diagnostics else OBJECT_PROMPT_VERSION_NO_DIAGNOSTICS

    @property
    def action_layer_version(self) -> str:
        return OBJECT_ACTION_LAYER_VERSION

    @property
    def server(self):
        """Back-compat shim for callers that still inspect env.server (logging)."""
        if self.pool is None or not self.pool.workers:
            return None
        return self.pool.workers[0].server

    @property
    def client(self):
        """Back-compat shim for callers that still call evaluate_completion-equivalent flows."""
        if self.pool is None or not self.pool.workers:
            return None
        return self.pool.workers[0].client

    def __enter__(self) -> "FactorioGRPOEnv":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def start(self) -> None:
        if self.pool is not None:
            return
        self.pool = ServerPool(n_workers=self.n_workers)
        self.pool.__enter__()

    def close(self) -> None:
        if self.pool is not None:
            self.pool.__exit__(None, None, None)
        self.pool = None

    def _client_for(self, worker_idx: int):
        if self.pool is None:
            self.start()
        assert self.pool is not None
        if worker_idx < 0 or worker_idx >= len(self.pool.workers):
            raise IndexError(f"worker_idx {worker_idx} out of range; have {len(self.pool.workers)} workers")
        return self.pool.workers[worker_idx].client

    def reset_seed(self, seed: int, worker_idx: int = 0) -> dict:
        client = self._client_for(worker_idx)
        cmd_json(client, "/trial_pause 1")
        return cmd_json(client, f"/trial_reset_seed {int(seed)}")

    def make_prompt(self, seed: int, worker_idx: int = 0) -> str:
        self.reset_seed(seed, worker_idx=worker_idx)
        client = self._client_for(worker_idx)
        state = cmd_json(client, "/trial_state")
        stats = cmd_json(client, "/trial_stats")
        debug = cmd_json(client, "/trial_debug") if self.object_diagnostics else None
        return self.make_prompt_from_state(state, float(stats["green_per_min"]), debug=debug)

    def make_prompt_from_state(
        self,
        state: dict[str, Any],
        green_per_min: float,
        debug: dict[str, Any] | None = None,
    ) -> str:
        return make_object_prompt(
            state,
            green_per_min,
            debug=debug,
            include_diagnostics=self.object_diagnostics,
            scaffolding=self.scaffolding,
        )

    def evaluate_completion(self, seed: int, completion: str, worker_idx: int = 0) -> dict[str, Any]:
        client = self._client_for(worker_idx)

        t0 = time.time()
        reset = self.reset_seed(seed, worker_idx=worker_idx)
        initial_state = cmd_json(client, "/trial_state")
        initial_stats = cmd_json(client, "/trial_stats")
        initial_debug = cmd_json(client, "/trial_debug") if self.object_diagnostics else None
        prompt = self.make_prompt_from_state(initial_state, float(initial_stats["green_per_min"]), debug=initial_debug)

        semantic_actions, parse_meta = parse_semantic_actions(completion, mode=self.parser_mode)
        semantic_parse_ok = bool(parse_meta.get("parse_ok"))
        semantic_parse_error = parse_meta.get("parse_error")
        if semantic_parse_ok:
            semantic_exec = apply_semantic_actions(client, initial_state, semantic_actions)
        else:
            semantic_exec = {
                "semantic_action_results": [{
                    "idx": None,
                    "action": None,
                    "ok": False,
                    "failure_label": "json_parse_error",
                    "error": semantic_parse_error,
                    "expanded_actions": [],
                    "expanded_action_results": [],
                }],
                "expanded_actions": [],
                "applied_expanded_actions": [],
                "expanded_action_results": [],
                "n_semantic_actions": 0,
                "n_semantic_ok": 0,
                "n_semantic_fail": 1,
                "n_expanded_actions": 0,
                "n_expanded_planned": 0,
                "n_expanded_ok": 0,
                "n_expanded_fail": 0,
            }
        semantic_action_results = list(semantic_exec["semantic_action_results"])
        expanded_actions = list(semantic_exec["expanded_actions"])
        applied_expanded_actions = list(semantic_exec["applied_expanded_actions"])
        expanded_action_results = list(semantic_exec["expanded_action_results"])
        n_semantic_actions = int(semantic_exec["n_semantic_actions"])
        n_semantic_ok = int(semantic_exec["n_semantic_ok"])
        n_semantic_fail = int(semantic_exec["n_semantic_fail"])
        n_expanded_actions = int(semantic_exec["n_expanded_actions"])
        n_expanded_planned = int(semantic_exec["n_expanded_planned"])
        n_expanded_ok = int(semantic_exec["n_expanded_ok"])
        n_expanded_fail = int(semantic_exec["n_expanded_fail"])
        actions = applied_expanded_actions
        action_results = expanded_action_results
        n_ok = n_expanded_ok
        n_fail = n_expanded_fail + max(0, n_semantic_fail - n_expanded_fail)

        tick0 = int(cmd(client, "/trial_tick"))
        cmd_json(client, f"/trial_speed {self.speed}")
        cmd_json(client, "/trial_pause 0")
        target = tick0 + self.k_ticks
        final_tick = wait_for_ticks(client, target)
        cmd_json(client, "/trial_pause 1")

        final_stats = cmd_json(client, "/trial_stats")
        final_state = cmd_json(client, "/trial_state")
        final_debug = cmd_json(client, "/trial_debug") if self.object_diagnostics else None
        reward = float(final_stats["green_per_min"])
        classification = classify_rollout(actions, action_results, final_state, reward)

        row: dict[str, Any] = {
            "seed": int(seed),
            "worker_idx": int(worker_idx),
            "layout_id": reset.get("layout_id"),
            "variant": reset.get("variant"),
            "scenario": reset.get("scenario"),
            "dx": reset.get("dx"),
            "dy": reset.get("dy"),
            "x_idx": reset.get("x_idx"),
            "y_idx": reset.get("y_idx"),
            "source_y": reset.get("source_y"),
            "prompt": prompt,
            "prompt_version": self.prompt_version,
            "action_layer": self.action_layer,
            "action_layer_version": self.action_layer_version,
            "object_diagnostics": self.object_diagnostics,
            "parser_mode": self.parser_mode,
            "reward_horizon_ticks": self.k_ticks,
            "completion": completion,
            "actions": actions,
            "action_results": action_results,
            "n_actions": len(actions),
            "n_ok": n_ok,
            "n_fail": n_fail,
            "initial_green_per_min": float(initial_stats["green_per_min"]),
            "green_per_min": reward,
            "green_total": int(final_stats["green_total"]),
            "initial_state": initial_state,
            "initial_debug": initial_debug,
            "final_state": final_state,
            "final_debug": final_debug,
            "classification": classification,
            "tick0": tick0,
            "tick_final": final_tick,
            "ran_ticks": final_tick - tick0,
            "wall_seconds": time.time() - t0,
        }
        row.update({
            "semantic_completion_raw": completion,
            "semantic_actions": semantic_actions,
            "semantic_parse_ok": semantic_parse_ok,
            "semantic_parse_error": semantic_parse_error,
            "semantic_action_results": semantic_action_results,
            "expanded_actions": expanded_actions,
            "applied_expanded_actions": actions,
            "expanded_action_results": expanded_action_results,
            "n_semantic_actions": n_semantic_actions,
            "n_semantic_ok": n_semantic_ok,
            "n_semantic_fail": n_semantic_fail,
            "n_expanded_actions": n_expanded_actions,
            "n_expanded_planned": n_expanded_planned,
            "n_expanded_ok": n_expanded_ok,
            "n_expanded_fail": n_expanded_fail,
        })
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(row) + "\n"
            with self._log_lock, self.log_path.open("a") as fh:
                fh.write(line)
        return row

    def reward(self, seed: int, completion: str, worker_idx: int = 0) -> float:
        return float(self.evaluate_completion(seed, completion, worker_idx=worker_idx)["green_per_min"])


_GLOBAL_ENV: FactorioGRPOEnv | None = None


def _env() -> FactorioGRPOEnv:
    global _GLOBAL_ENV
    if _GLOBAL_ENV is None:
        _GLOBAL_ENV = FactorioGRPOEnv()
        _GLOBAL_ENV.start()
    return _GLOBAL_ENV


def close_global_env() -> None:
    global _GLOBAL_ENV
    if _GLOBAL_ENV is not None:
        _GLOBAL_ENV.close()
        _GLOBAL_ENV = None


atexit.register(close_global_env)


def make_prompt(seed: int) -> str:
    return _env().make_prompt(seed)


def evaluate_completion(seed: int, completion: str) -> dict[str, Any]:
    return _env().evaluate_completion(seed, completion)


def reward(seed: int, completion: str) -> float:
    return _env().reward(seed, completion)


def smoke(args: argparse.Namespace) -> None:
    log_path = LOG_DIR / f"smoke_{int(time.time())}.jsonl"
    noop_completion = "[]\n"
    cases = [
        {
            "name": "seed0_noop",
            "seed": 0,
            "completion": noop_completion,
            "min_reward": 4.5,
        },
        {
            "name": "seed0_am3_swap",
            "seed": 0,
            "script": "oracle_am3_replace",
            "min_reward": 11.5,
        },
        {
            "name": "seed2_fix_output",
            "seed": 2,
            "script": "oracle_repair_only",
            "min_reward": 4.0,
        },
        {
            "name": "seed4_fix_recipe",
            "seed": 4,
            "script": "oracle_repair_only",
            "min_reward": 4.5,
        },
    ]

    n_workers = max(1, args.n_workers)
    with FactorioGRPOEnv(
        k_ticks=args.k_ticks,
        speed=args.speed,
        log_path=log_path,
        parser_mode=args.parser_mode,
        action_layer=args.action_layer,
        object_diagnostics=args.object_diagnostics == "on",
        n_workers=n_workers,
    ) as env:
        ports = [w.server.rcon_port for w in env.pool.workers]
        print(f"connected. workers on rcon ports {ports}")
        for idx, case in enumerate(cases):
            worker_idx = idx % n_workers
            completion = case.get("completion")
            if completion is None:
                env.reset_seed(case["seed"], worker_idx=worker_idx)
                client = env._client_for(worker_idx)
                state = cmd_json(client, "/trial_state")
                completion = get_oracle(case["script"], action_layer=args.action_layer)(state)
            row = env.evaluate_completion(case["seed"], completion, worker_idx=worker_idx)
            ok = row["green_per_min"] >= case["min_reward"]
            print(
                f"{case['name']}: seed={case['seed']} worker={worker_idx} scenario={row['scenario']} "
                f"reward={row['green_per_min']:.2f} actions={row['n_actions']} "
                f"ok={row['n_ok']} fail={row['n_fail']} class={row['classification']['label']} "
                f"threshold={'ok' if ok else 'FAIL'}",
                flush=True,
            )
            if not ok:
                raise AssertionError(f"{case['name']} reward below expected threshold")
    print(f"wrote {log_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode")

    smoke_ap = sub.add_parser("smoke")
    smoke_ap.add_argument("--k_ticks", type=int, default=3 * 60 * 60)
    smoke_ap.add_argument("--speed", type=float, default=64.0)
    smoke_ap.add_argument("--parser_mode", choices=["forgiving", "strict"], default="forgiving")
    smoke_ap.add_argument("--action_layer", choices=ACTION_LAYER_CHOICES, default="object_json")
    smoke_ap.add_argument("--object_diagnostics", choices=["on", "off"], default="on")
    smoke_ap.add_argument("--scaffolding", choices=SCAFFOLDING_CHOICES, default="full")
    smoke_ap.add_argument("--n_workers", type=int, default=1)

    prompt_ap = sub.add_parser("prompt")
    prompt_ap.add_argument("seed", type=int)
    prompt_ap.add_argument("--action_layer", choices=ACTION_LAYER_CHOICES, default="object_json")
    prompt_ap.add_argument("--object_diagnostics", choices=["on", "off"], default="on")

    args = ap.parse_args()
    if args.mode == "smoke":
        smoke(args)
    elif args.mode == "prompt":
        with FactorioGRPOEnv(action_layer=args.action_layer, object_diagnostics=args.object_diagnostics == "on") as env:
            print(env.make_prompt(args.seed))
    else:
        ap.print_help()
        raise SystemExit(2)


if __name__ == "__main__":
    main()
