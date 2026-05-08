"""Seeded Factorio GRPO trainer.

Trains a LoRA policy with TRL's GRPOTrainer. Each scenario prompt is sampled
multiple times, the completions are executed in parallel against a pool of
Factorio workers, and TRL turns the within-group rewards into relative
advantages for the clipped GRPO update.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, os.path.dirname(__file__))
from action_layer import (  # noqa: E402
    ACTION_LAYER_VERSION as OBJECT_ACTION_LAYER_VERSION,
    OBJECT_PROMPT_VERSION,
    OBJECT_PROMPT_VERSION_BARE,
    OBJECT_PROMPT_VERSION_NO_DIAGNOSTICS,
    SCAFFOLDING_CHOICES,
)
from config import MODEL_ID  # noqa: E402
from grpo_env import ACTION_LAYER_CHOICES, FactorioGRPOEnv, parse_seed_range  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs/train/grpo"
ADAPTER_DIR = ROOT / "adapters"


def completion_to_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        chunks = []
        for message in completion:
            if isinstance(message, dict):
                content = message.get("content", "")
                if isinstance(content, str):
                    chunks.append(content)
                elif isinstance(content, list):
                    chunks.extend(str(part.get("text", "")) for part in content if isinstance(part, dict))
            else:
                chunks.append(str(message))
        return "\n".join(chunk for chunk in chunks if chunk)
    return str(completion)


class FactorioReward:
    __name__ = "factorio_reward"

    def __init__(self, env: FactorioGRPOEnv):
        self.env = env
        self.count = 0
        self._executor = ThreadPoolExecutor(max_workers=max(1, env.n_workers))
        self._lock = __import__("threading").Lock()

    def _evaluate_one(self, idx: int, scenario_seed: int, completion: Any) -> dict[str, Any]:
        worker_idx = idx % self.env.n_workers
        text = completion_to_text(completion)
        return self.env.evaluate_completion(int(scenario_seed), text, worker_idx=worker_idx)

    def __call__(
        self,
        prompts: list[Any],
        completions: list[Any],
        seed: list[int],
        log_extra=None,
        log_metric=None,
        **_: Any,
    ) -> list[float]:
        del prompts  # Rewards are determined by the seed and completion execution.
        n = len(completions)
        rows = list(self._executor.map(
            lambda i: self._evaluate_one(i, seed[i], completions[i]),
            range(n),
        ))

        rewards: list[float] = []
        labels: list[str] = []
        n_actions_list: list[int] = []
        ok_counts: list[int] = []
        fail_counts: list[int] = []
        valid_rates: list[float] = []
        collision_rates: list[float] = []
        parse_ok_rates: list[float] = []
        broken: list[float] = []
        no_op: list[float] = []
        am2: list[float] = []
        am3: list[float] = []
        ge7: list[float] = []
        ge12: list[float] = []
        gt13: list[float] = []
        repair_action: list[float] = []
        am2_action: list[float] = []
        am3_action: list[float] = []
        group_rewards: dict[int, list[float]] = {}

        for i, row in enumerate(rows):
            scenario_seed = int(seed[i])
            reward = float(row["green_per_min"])
            cls = row.get("classification") or {}
            label = str(cls.get("label") or "unknown")
            if row.get("action_layer") == "object_json":
                n_actions = int(row.get("n_semantic_actions") or 0)
                n_ok = int(row.get("n_semantic_ok") or 0)
                n_fail = int(row.get("n_semantic_fail") or 0)
                parse_ok_rates.append(1.0 if row.get("semantic_parse_ok") else 0.0)
            else:
                n_actions = int(row.get("n_actions") or 0)
                n_ok = int(row.get("n_ok") or 0)
                n_fail = int(row.get("n_fail") or 0)
            denom = max(n_ok + n_fail, 1)
            actions = list(row.get("expanded_actions") or row.get("actions") or [])
            has_repair_action = any(
                a.startswith("/trial_recipe ")
                or a.startswith("/trial_place inserter ")
                or a.startswith("/trial_place small-electric-pole ")
                for a in actions
            )
            has_am2_action = any("assembling-machine-2" in a for a in actions)
            has_am3_action = any("assembling-machine-3" in a for a in actions)

            with self._lock:
                self.count += 1
                count = self.count
            rewards.append(reward)
            labels.append(label)
            n_actions_list.append(n_actions)
            ok_counts.append(n_ok)
            fail_counts.append(n_fail)
            valid_rates.append(n_ok / denom)
            collision_rates.append(float(cls.get("collision_rate") or 0.0))
            broken.append(1.0 if label == "broken" else 0.0)
            no_op.append(1.0 if label == "no_op" else 0.0)
            am2.append(1.0 if label == "am2" else 0.0)
            am3.append(1.0 if label in {"am3", "multi_am3"} else 0.0)
            ge7.append(1.0 if reward >= 7.0 else 0.0)
            ge12.append(1.0 if reward >= 12.0 else 0.0)
            gt13.append(1.0 if reward > 13.0 else 0.0)
            repair_action.append(1.0 if has_repair_action else 0.0)
            am2_action.append(1.0 if has_am2_action else 0.0)
            am3_action.append(1.0 if has_am3_action else 0.0)
            group_rewards.setdefault(scenario_seed, []).append(reward)

            print(
                f"[reward {count:>4d}] seed={scenario_seed:>4d} "
                f"scenario={row.get('scenario')} reward={reward:5.2f} "
                f"actions={n_actions:>2d} ok={n_ok:>2d} fail={n_fail:>2d} label={label}",
                flush=True,
            )

        if log_extra is not None:
            log_extra("seed", [int(s) for s in seed])
            log_extra("reward", rewards)
            log_extra("label", labels)
            log_extra("n_actions", n_actions_list)
            log_extra("n_ok", ok_counts)
            log_extra("n_fail", fail_counts)
            log_extra("valid_rate", valid_rates)
            log_extra("collision_rate", collision_rates)
            log_extra("am3_action", am3_action)
            if parse_ok_rates:
                log_extra("semantic_parse_ok", parse_ok_rates)
        if log_metric is not None and rewards:
            grouped = [vals for vals in group_rewards.values() if len(vals) > 1]
            group_stds = [statistics.pstdev(vals) for vals in grouped]
            group_spreads = [max(vals) - min(vals) for vals in grouped]
            log_metric("factorio/valid_action_rate", statistics.mean(valid_rates))
            log_metric("factorio/collision_rate", statistics.mean(collision_rates))
            if parse_ok_rates:
                log_metric("factorio/semantic_parse_ok_rate", statistics.mean(parse_ok_rates))
            log_metric("factorio/actions_mean", statistics.mean(n_actions_list))
            log_metric("factorio/fail_actions_mean", statistics.mean(fail_counts))
            log_metric("factorio/reward_mean", statistics.mean(rewards))
            log_metric("factorio/reward_std", statistics.pstdev(rewards) if len(rewards) > 1 else 0.0)
            log_metric("factorio/reward_group_std_mean", statistics.mean(group_stds) if group_stds else 0.0)
            log_metric("factorio/reward_group_spread_mean", statistics.mean(group_spreads) if group_spreads else 0.0)
            log_metric("factorio/reward_group_zero_std_rate", statistics.mean([1.0 if s == 0.0 else 0.0 for s in group_stds]) if group_stds else 0.0)
            log_metric("factorio/broken_rate", statistics.mean(broken))
            log_metric("factorio/no_op_rate", statistics.mean(no_op))
            log_metric("factorio/am2_rate", statistics.mean(am2))
            log_metric("factorio/am3_rate", statistics.mean(am3))
            log_metric("factorio/reward_ge7_rate", statistics.mean(ge7))
            log_metric("factorio/reward_ge12_rate", statistics.mean(ge12))
            log_metric("factorio/reward_gt13_rate", statistics.mean(gt13))
            log_metric("factorio/repair_action_rate", statistics.mean(repair_action))
            log_metric("factorio/am2_action_rate", statistics.mean(am2_action))
            log_metric("factorio/am3_action_rate", statistics.mean(am3_action))
            print(
                "[reward-summary] "
                f"mean={statistics.mean(rewards):.2f} "
                f"std={(statistics.pstdev(rewards) if len(rewards) > 1 else 0.0):.2f} "
                f"group_std={statistics.mean(group_stds) if group_stds else 0.0:.2f} "
                f">=7={statistics.mean(ge7):.0%} >=12={statistics.mean(ge12):.0%} "
                f"broken={statistics.mean(broken):.0%} am3_action={statistics.mean(am3_action):.0%}",
                flush=True,
            )
        return rewards


def build_dataset(env: FactorioGRPOEnv, seeds: list[int]) -> Dataset:
    rows = []
    for scenario_seed in seeds:
        prompt = env.make_prompt(scenario_seed)
        rows.append({
            "prompt": [{"role": "user", "content": prompt}],
            "seed": int(scenario_seed),
        })
        print(f"[data] seed={scenario_seed} prompt_chars={len(prompt)}", flush=True)
    return Dataset.from_list(rows)


def lora_config(rank: int) -> LoraConfig:
    return LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.05,
        # Gemma 4 includes non-text towers; scope LoRA to text transformer linears.
        target_modules=(
            r".*language_model\.layers\.\d+\."
            r"(self_attn|mlp)\."
            r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
        ),
        bias="none",
        task_type="CAUSAL_LM",
    )


def write_metadata(path: Path, data: dict[str, Any]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "grpo_run.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=None, help="optimizer steps to run")
    ap.add_argument("--iters", type=int, default=None, help="deprecated alias for --steps")
    ap.add_argument("--scenario_seeds", type=str, default="0:7", help="inclusive range a:b or comma list")
    ap.add_argument("--group_size", type=int, default=4, help="GRPO samples per prompt")
    ap.add_argument("--out", type=Path, default=None, help="adapter output directory")
    ap.add_argument("--init_adapter", type=Path, default=None, help="continue from an existing LoRA adapter")
    ap.add_argument("--n_workers", type=int, default=4, help="parallel Factorio workers")
    ap.add_argument("--k_ticks", type=int, default=3 * 60 * 60)
    ap.add_argument("--speed", type=float, default=64.0)
    ap.add_argument("--temperature", type=float, default=1.1)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=192)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--beta", type=float, default=0.02, help="KL coefficient to reference policy")
    ap.add_argument("--epsilon", type=float, default=0.2, help="PPO/GRPO clipping epsilon")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loss_type", type=str, default="grpo", choices=["grpo", "bnpo", "dr_grpo", "dapo"])
    ap.add_argument("--parser_mode", choices=["forgiving", "strict"], default="forgiving")
    ap.add_argument("--action_layer", choices=ACTION_LAYER_CHOICES, default="object_json")
    ap.add_argument("--object_diagnostics", choices=["on", "off"], default="on")
    ap.add_argument("--scaffolding", choices=SCAFFOLDING_CHOICES, default="full")
    args = ap.parse_args()
    optimizer_steps = args.steps if args.steps is not None else (args.iters if args.iters is not None else 1)

    if args.group_size < 2:
        raise ValueError("GRPO requires --group_size >= 2")

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    set_seed(args.seed)
    torch.manual_seed(args.seed)

    run_id = time.strftime("%Y%m%d_%H%M%S")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = args.out or (ADAPTER_DIR / f"grpo_run_{run_id}")
    reward_log = LOG_DIR / f"train_{run_id}.jsonl"
    seeds = parse_seed_range(args.scenario_seeds)
    if args.scaffolding == "bare":
        prompt_version = OBJECT_PROMPT_VERSION_BARE
    elif args.object_diagnostics == "on":
        prompt_version = OBJECT_PROMPT_VERSION
    else:
        prompt_version = OBJECT_PROMPT_VERSION_NO_DIAGNOSTICS
    action_layer_version = OBJECT_ACTION_LAYER_VERSION

    metadata = {
        "model_id": MODEL_ID,
        "scenario_seeds": seeds,
        "group_size": args.group_size,
        "optimizer_steps": optimizer_steps,
        "n_workers": args.n_workers,
        "k_ticks": args.k_ticks,
        "speed": args.speed,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_new_tokens": args.max_new_tokens,
        "lr": args.lr,
        "rank": args.rank,
        "beta": args.beta,
        "epsilon": args.epsilon,
        "loss_type": args.loss_type,
        "parser_mode": args.parser_mode,
        "prompt_version": prompt_version,
        "action_layer": args.action_layer,
        "action_layer_version": action_layer_version,
        "object_diagnostics": args.object_diagnostics,
        "scaffolding": args.scaffolding,
        "seed": args.seed,
        "init_adapter": str(args.init_adapter) if args.init_adapter is not None else None,
        "out_adapter": str(out_dir),
        "reward_log": str(reward_log),
    }

    print(f"[grpo] seeds={seeds[:8]}{'...' if len(seeds)>8 else ''} (n={len(seeds)})", flush=True)
    print(f"[grpo] reward log -> {reward_log}", flush=True)
    print(f"[grpo] adapter out -> {out_dir}", flush=True)
    print(f"[grpo] n_workers={args.n_workers}", flush=True)

    env = FactorioGRPOEnv(
        k_ticks=args.k_ticks,
        speed=args.speed,
        log_path=reward_log,
        parser_mode=args.parser_mode,
        action_layer=args.action_layer,
        object_diagnostics=args.object_diagnostics == "on",
        scaffolding=args.scaffolding,
        n_workers=args.n_workers,
    )
    try:
        env.start()
        train_ds = build_dataset(env, seeds)

        tok = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left", truncation_side="left")
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id

        print("[grpo] loading base model ...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="cuda" if torch.cuda.is_available() else "cpu",
        )

        peft_cfg = lora_config(args.rank)
        if args.init_adapter is not None:
            from peft import PeftModel

            print(f"[grpo] continuing from adapter {args.init_adapter}", flush=True)
            model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
            peft_cfg = None

        grpo_args = GRPOConfig(
            output_dir=str(out_dir),
            max_steps=optimizer_steps,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=args.group_size,
            num_generations=args.group_size,
            learning_rate=args.lr,
            bf16=torch.cuda.is_available(),
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            remove_unused_columns=False,
            max_completion_length=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            beta=args.beta,
            epsilon=args.epsilon,
            loss_type=args.loss_type,
            shuffle_dataset=True,
            seed=args.seed,
            disable_dropout=True,
        )

        trainer = GRPOTrainer(
            model=model,
            args=grpo_args,
            reward_funcs=FactorioReward(env),
            train_dataset=train_ds,
            processing_class=tok,
            peft_config=peft_cfg,
        )

        print("[grpo] training ...", flush=True)
        trainer.train()
        out_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(out_dir))
        tok.save_pretrained(str(out_dir))
        write_metadata(out_dir, metadata)
        print(f"[grpo] saved adapter -> {out_dir}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
