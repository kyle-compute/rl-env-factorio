#!/usr/bin/env bash
# One-shot launch script: train pi1..pi6 + pi_single + pi1_bare, then evaluate
# every policy on the held-out range, then run the report tables.
#
# Defaults match the day-zero contract in ONE_SHOT.md:
#   - train seeds 0:255, group=4, T=6 stages of 32 steps
#   - matched-compute control pi_single = 192 single-stage steps
#   - bare-prompt ablation pi1_bare = 32 steps under bare scaffolding
#   - held-out evaluation on seeds 2000:2095, x4
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -d .venv ]; then
  PATH="$(pwd)/.venv/bin:$PATH"
  export PATH
fi

NWORKERS="${NWORKERS:-4}"
TRAIN_SEEDS="${TRAIN_SEEDS:-0:255}"
HELDOUT_SEEDS="${HELDOUT_SEEDS:-2000:2095}"
HELDOUT_X="${HELDOUT_X:-4}"
STAGE_STEPS="${STAGE_STEPS:-32}"
SINGLE_STEPS="${SINGLE_STEPS:-192}"
TEMP="${TEMP:-1.1}"
MAXNEW="${MAXNEW:-192}"

mkdir -p adapters logs/eval/heldout logs/eval/oracle logs/eval/scaffolding

train_args=(
  --scenario_seeds "$TRAIN_SEEDS"
  --n_workers "$NWORKERS"
  --temperature "$TEMP"
  --max_new_tokens "$MAXNEW"
)

eval_args=(
  --seeds "$HELDOUT_SEEDS"
  --samples_per_seed "$HELDOUT_X"
  --n_workers "$NWORKERS"
  --temperature "$TEMP"
  --max_new_tokens "$MAXNEW"
)

# --- 1. Train T=6 sequence (sequential; each stage continues from the previous) ---
for i in 1 2 3 4 5 6; do
  prev=$((i - 1))
  out="adapters/pi$i"
  if [ -d "$out" ]; then
    echo "[run] $out already exists; skipping"
    continue
  fi
  echo "[run] training pi$i (steps=$STAGE_STEPS, init=pi$prev)"
  if [ "$i" = "1" ]; then
    python scripts/train_grpo.py "${train_args[@]}" --steps "$STAGE_STEPS" --out "$out"
  else
    python scripts/train_grpo.py "${train_args[@]}" --steps "$STAGE_STEPS" \
      --init_adapter "adapters/pi$prev" --out "$out"
  fi
done

# --- 2. Matched-compute control: 192-step single-stage from pi0 ---
if [ ! -d adapters/pi_single ]; then
  echo "[run] training pi_single (steps=$SINGLE_STEPS, init=pi0)"
  python scripts/train_grpo.py "${train_args[@]}" --steps "$SINGLE_STEPS" --out adapters/pi_single
fi

# --- 3. Scaffolding ablation: 32 steps under bare scaffolding from pi0 ---
if [ ! -d adapters/pi1_bare ]; then
  echo "[run] training pi1_bare (steps=$STAGE_STEPS, init=pi0, scaffolding=bare)"
  python scripts/train_grpo.py "${train_args[@]}" --steps "$STAGE_STEPS" --scaffolding bare \
    --out adapters/pi1_bare
fi

# --- 4. Held-out evaluation: pi0..pi6 + pi_single, x4 ---
for p in pi0 pi1 pi2 pi3 pi4 pi5 pi6 pi_single; do
  out="logs/eval/heldout/${p}.jsonl"
  if [ -s "$out" ]; then
    echo "[run] $out already exists and non-empty; skipping"
    continue
  fi
  echo "[run] evaluating $p on $HELDOUT_SEEDS x$HELDOUT_X"
  if [ "$p" = "pi0" ]; then
    python scripts/eval_policy.py "${eval_args[@]}" \
      --policy_id "$p" --policy_type lm --out "$out"
  else
    python scripts/eval_policy.py "${eval_args[@]}" \
      --policy_id "$p" --policy_type lm --adapter "adapters/$p" --out "$out"
  fi
done

# --- 5. Scaffolding ablation: pi0_bare + pi1_bare evaluated under bare prompt ---
if [ ! -s logs/eval/scaffolding/pi0_bare.jsonl ]; then
  echo "[run] evaluating pi0_bare on $HELDOUT_SEEDS x$HELDOUT_X (bare scaffolding)"
  python scripts/eval_policy.py "${eval_args[@]}" --scaffolding bare \
    --policy_id pi0_bare --policy_type lm --out logs/eval/scaffolding/pi0_bare.jsonl
fi
if [ ! -s logs/eval/scaffolding/pi1_bare.jsonl ]; then
  echo "[run] evaluating pi1_bare on $HELDOUT_SEEDS x$HELDOUT_X (bare scaffolding)"
  python scripts/eval_policy.py "${eval_args[@]}" --scaffolding bare \
    --policy_id pi1_bare --policy_type lm --adapter adapters/pi1_bare \
    --out logs/eval/scaffolding/pi1_bare.jsonl
fi

# --- 6. Oracles (deterministic, single-sample on held-out) ---
oracle_eval_args=(
  --seeds "$HELDOUT_SEEDS"
  --samples_per_seed 1
  --n_workers "$NWORKERS"
)
if [ ! -s logs/eval/oracle/oracle_am3_replace.jsonl ]; then
  echo "[run] evaluating oracle_am3_replace on $HELDOUT_SEEDS"
  python scripts/eval_policy.py "${oracle_eval_args[@]}" \
    --policy_id oracle_am3_replace --policy_type script --script oracle_am3_replace \
    --out logs/eval/oracle/oracle_am3_replace.jsonl
fi
if [ ! -s logs/eval/oracle/oracle_repair_only.jsonl ]; then
  echo "[run] evaluating oracle_repair_only on $HELDOUT_SEEDS"
  python scripts/eval_policy.py "${oracle_eval_args[@]}" \
    --policy_id oracle_repair_only --policy_type script --script oracle_repair_only \
    --out logs/eval/oracle/oracle_repair_only.jsonl
fi

# --- 7. Reports ---
./scripts/reproduce_reports.sh
