#!/usr/bin/env bash
# Regenerate every report table from the held-out / oracle / scaffolding logs.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -d .venv ]; then
  PATH="$(pwd)/.venv/bin:$PATH"
  export PATH
fi

PYTHON="${PYTHON:-python}"
export PYTHONDONTWRITEBYTECODE=1

heldout_dir=logs/eval/heldout
scaffold_dir=logs/eval/scaffolding
oracle_dir=logs/eval/oracle
train_dir=logs/train/grpo

have() { [ -s "$1" ]; }
all_have() { for f in "$@"; do have "$f" || return 1; done; return 0; }

# ---------------------------------------------------------------------------
# 1. T=6 trajectory + main pass criterion (held-out 2000:2095, x4)
# ---------------------------------------------------------------------------
if all_have "$heldout_dir"/pi{0,1,2,3,4,5,6}.jsonl; then
  echo "=== T=6 trajectory on held-out 2000:2095 (x4, n=384) ==="
  "$PYTHON" scripts/report_research.py \
    --policy "pi0=$heldout_dir/pi0.jsonl" \
    --policy "pi1=$heldout_dir/pi1.jsonl" \
    --policy "pi2=$heldout_dir/pi2.jsonl" \
    --policy "pi3=$heldout_dir/pi3.jsonl" \
    --policy "pi4=$heldout_dir/pi4.jsonl" \
    --policy "pi5=$heldout_dir/pi5.jsonl" \
    --policy "pi6=$heldout_dir/pi6.jsonl" \
    --bootstrap_rounds 5000
fi

# ---------------------------------------------------------------------------
# 2. Matched-compute control (pi_single vs pi6, both held-out x4)
# ---------------------------------------------------------------------------
if all_have "$heldout_dir/pi0.jsonl" "$heldout_dir/pi_single.jsonl" "$heldout_dir/pi6.jsonl"; then
  echo
  echo "=== Matched-compute control: pi_single (192 single-stage) vs pi6 (6x32 staged) ==="
  "$PYTHON" scripts/report_research.py \
    --policy "pi0=$heldout_dir/pi0.jsonl" \
    --policy "pi_single=$heldout_dir/pi_single.jsonl" \
    --policy "pi6=$heldout_dir/pi6.jsonl" \
    --bootstrap_rounds 5000
fi

# ---------------------------------------------------------------------------
# 3. Oracle regret on held-out (T=6 + oracles)
# ---------------------------------------------------------------------------
if all_have "$oracle_dir/oracle_am3_replace.jsonl" "$oracle_dir/oracle_repair_only.jsonl" \
            "$heldout_dir"/pi{0,6}.jsonl; then
  echo
  echo "=== Oracle regret on held-out 2000:2095 ==="
  "$PYTHON" scripts/report_research.py \
    --policy "pi0=$heldout_dir/pi0.jsonl" \
    --policy "pi6=$heldout_dir/pi6.jsonl" \
    --oracle "oracle_repair=$oracle_dir/oracle_repair_only.jsonl" \
    --oracle "oracle_am3=$oracle_dir/oracle_am3_replace.jsonl" \
    --bootstrap_rounds 5000
fi

# ---------------------------------------------------------------------------
# 4. Scaffolding ablation (bare prompt: pi0_bare vs pi1_bare on held-out)
# ---------------------------------------------------------------------------
if all_have "$scaffold_dir/pi0_bare.jsonl" "$scaffold_dir/pi1_bare.jsonl"; then
  echo
  echo "=== Scaffolding ablation (bare prompt: pi0_bare -> pi1_bare on held-out 2000:2095) ==="
  "$PYTHON" scripts/report_research.py \
    --policy "pi0_bare=$scaffold_dir/pi0_bare.jsonl" \
    --policy "pi1_bare=$scaffold_dir/pi1_bare.jsonl" \
    --bootstrap_rounds 5000
fi

# ---------------------------------------------------------------------------
# 5. Training curves (per-stage rollout summary)
# ---------------------------------------------------------------------------
if compgen -G "$train_dir/train_*.jsonl" >/dev/null; then
  echo
  echo "=== Training curves (per-stage rollout summary) ==="
  "$PYTHON" scripts/report_training.py "$train_dir"/train_*.jsonl \
    --adapters_dir adapters
fi

# ---------------------------------------------------------------------------
# 6. Auto-fill RESULTS.md placeholders from the held-out logs
# ---------------------------------------------------------------------------
if all_have "$heldout_dir"/pi{0,1,2,3,4,5,6,_single}.jsonl; then
  echo
  echo "=== Auto-filling RESULTS.md ==="
  "$PYTHON" scripts/fill_results.py
fi
