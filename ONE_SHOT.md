# One-Shot Experimental Contract

Single pre-registered experiment that produces the submission in one batch
(~3.5–4 hr on RTX 4080 + 9950X with 4-worker parallel sims). All decisions are
locked at day zero and not revisited after seeing any results.

## Day-zero decisions (do not revisit after seeing any results)

- **Task**: language model edits Factorio floorplans to maximize green-science/min; reward is the simulator-measured rate.
- **Baseline π0**: `google/gemma-4-E2B-it`. Apache-2.0, ungated, ~5B params bf16, fits in 16 GB with headroom for LoRA + 4 co-located Factorio workers.
- **Action layer**: `object_json`. Semantic JSON list of edits, strict parser. No version sweep.
- **Prompts**: `agent_object_json` (full) and `agent_object_json_bare` (ablation). Both written and frozen before any RL.
- **Splits** (locked, disjoint, generated from one seeded `scenario_from_seed`):
  - Train: `0:255` — visible to GRPO
  - Held-out: `2000:2095` — touched only after all training is finished
- **T**: 6 GRPO stages × 32 steps each. Committed before any results.
- **Hyperparameters**: LoRA r=16, lr=5e-6, group=4, KL=0.02, ε=0.2, max_new_tokens=192, temperature=1.1, top_p=0.95, reward_horizon=10800 ticks at 64× speed.
- **Eval generation seed**: 9300, `effective = 9300 + scenario*1009 + sample_idx`.

## Pre-registered controls (run unconditionally, not "if reviewer asks")

1. **π_single**: 192-step single-stage adapter from π0. Same total optimizer compute as π0→π6. Rules out "more compute alone explains it."
2. **π1_bare**: T=1 under bare prompt. Bounds the GRPO claim to the scaffolded decision space.
3. **Scripted oracles** `oracle_am3_replace` (upper) and `oracle_repair_only` (lower). Bound π0's regret.

## Pre-registered diagnostics (logged from the first rollout, never retrofitted)

Each rollout row contains: `seed, sample_idx, prompt, completion, parsed_actions, expanded_actions, action_results, final_state, semantic_parse_ok, classification, green_per_min`. `report_research.py` supports paired bootstrap CI, broken-conditioned slicing, parse-failure dumps, and AM-rate breakdowns.

## Pass criterion (all three must hold on held-out 2000:2095, x4, n=384)

1. `mean(π6 − π0)` paired bootstrap 95% CI excludes zero.
2. `mean(π6 − π0) > max single-step gain in π0 → … → π6`.
3. `mean(π6 − π0) > mean(π_single − π0)`.

## The single batch run (unattended, ~3.5–4 hr)

```bash
bash scripts/run_one_shot.sh
```

That orchestrates four phases:

1. **Smoke** (~1 min): `harness.py smoke`, `harness.py pool 4`, `grpo_env.py smoke --n_workers 4`. Run before launching the batch — all three must pass.
2. **Train** (~2 hr): π1..π6 sequentially (each 32 steps from previous), then π_single (192 steps from π0), then π1_bare (32 steps under bare scaffolding from π0).
3. **Eval** (~1.5 hr): π0..π6 + π_single on held-out 2000:2095 x4; π0_bare and π1_bare under bare scaffolding; oracles single-sample.
4. **Reports** (<5 min): `reproduce_reports.sh` renders every table.

## Submission artifacts

- `adapters/pi{1..6}/`, `adapters/pi_single/`, `adapters/pi1_bare/`
- `logs/eval/heldout/{pi0..pi6,pi_single}.jsonl`
- `logs/eval/oracle/oracle_{am3_replace,repair_only}.jsonl`
- `logs/eval/scaffolding/{pi0_bare,pi1_bare}.jsonl`
- `logs/train/grpo/train_*.jsonl` — one per training run
- `README.md`, `METHOD.md`, `RESULTS.md` — prose, no caveats added after results.

## Things you explicitly do not do

- Iterate prompts on validation. Lock the prompt before any RL.
- Add controls or ablations after seeing the first numbers. They are in the contract or out of the submission.
- Extend T after seeing T=3 looked good. T was committed on day zero.
- Touch the held-out range until everything else is finished and frozen.
- Tune hyperparameters on validation. The hyperparameter table above is final.

If a reviewer asks "but what about X?" and X is not in the contract, the honest answer is "out of scope for this submission." That is preferable to retrofitting an answer on a contaminated split.
