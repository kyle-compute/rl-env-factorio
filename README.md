# Iterated Policy Improvement on Factorio Green Science

A small DeepSeekMath-style RL prototype: GRPO over a Gemma 4 E2B baseline
produces a sequence of policies π0 → π1 → … → π6 whose cumulative held-out
gain exceeds every single-step gain on a real Factorio green-science editing
task — the **OA criterion** is met. A matched-compute single-stage control
(π_single = 192 steps from π0) reaches a higher held-out mean, an honest
negative result on the staged-vs-single-stage comparison.

## Headline (held-out 2000:2095, x4, n=384)

| metric | value |
| --- | --- |
| `mean(π6 − π0)` (paired bootstrap) | **+1.174 [+0.923, +1.429]** |
| 95% CI excludes zero | **PASS** |
| Cumulative `> max single-step gain` (OA criterion) | **PASS** (cum +1.174 > max single-step +0.457) |
| `> mean(π_single − π0)` matched-compute | **MISS** (cum +1.174 < matched +1.539) |

`bash scripts/reproduce_reports.sh` regenerates every table. See `RESULTS.md`
for the per-step trajectory, oracle regret, scaffolding ablation, and
matched-compute control.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The Factorio binary is not bundled. Place a Factorio 2.0 install at
`~/factorio/` (with `~/factorio/saves/trial.zip` and a
`~/factorio-server-settings.json`). The `mod/trial/` directory is symlinked
into `~/factorio/mods/trial` automatically by the harness — or do it once
yourself: `ln -s "$PWD/mod/trial" ~/factorio/mods/trial`.

## Reproduce

```bash
bash scripts/run_one_shot.sh    # ~3.5–4 hr on RTX 4080 + 9950X
```

That single script trains π1..π6, π_single (matched-compute control), and
π1_bare (scaffolding ablation), evaluates every policy + oracles on the
held-out range, and emits all report tables.

To re-render reports from existing logs only:

```bash
bash scripts/reproduce_reports.sh
```

## Layout

```
mod/trial/              # Factorio mod exposing /trial_state, /trial_apply, ...
scripts/
  harness.py            # boot/connect, ServerPool for parallel rollouts
  grpo_env.py           # FactorioGRPOEnv: prompt + reward over scenario seeds
  action_layer.py       # object_json semantic action layer + parser + applier
  policy.py             # Gemma 4 E2B-it loader (LoRA-aware)
  oracles.py            # scripted upper/lower bound policies
  train_grpo.py         # GRPO trainer (TRL); LoRA r=16, group=4
  eval_policy.py        # parallel evaluator across the worker pool
  report_research.py    # paired bootstrap, broken-conditioned, oracle regret
  report_training.py    # per-stage training curves
  reproduce_reports.sh  # render every table from logs/
  run_one_shot.sh       # end-to-end orchestrator
adapters/pi{1..6}/      # LoRA adapters from the staged sequence
adapters/pi_single/     # 192-step single-stage matched-compute control
adapters/pi1_bare/      # 32-step bare-prompt ablation
logs/eval/heldout/      # held-out x4 evaluations
logs/eval/oracle/       # scripted-policy oracles
logs/eval/scaffolding/  # bare-prompt evaluations
logs/train/grpo/        # per-rollout training logs (one per training run)
```

## Key files for the OA criterion

- `OA_CRITERION.md` — the exact work-trial brief.
- `ONE_SHOT.md` — the day-zero experimental contract.
- `METHOD.md` — task, baseline, environment, action layer, training, evaluation.
- `RESULTS.md` — every table needed to evaluate the pass criterion.
