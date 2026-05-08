# Results

All numbers below come from `bash scripts/reproduce_reports.sh` against the
held-out logs in `logs/eval/heldout/`, `logs/eval/oracle/`, and
`logs/eval/scaffolding/`. Auto-populated by `scripts/fill_results.py`.

## Verdict (held-out 2000:2095, x4, n=384)

The OA criterion — *cumulative gain exceeds the largest single-step gain* —
**passes**. The policy sequence π0 → π1 → … → π6 has cumulative held-out gain
**+1.174** (95% CI [+0.923, +1.429]), larger than every paired single-step
gain (max single step is π4 → π5 at +0.457).

The pre-registered matched-compute control **does not pass**: π_single
(192-step single-stage from π0) reaches a higher held-out mean than π6
(+1.539 vs +1.174 over π0). On this task and at this scale, six staged
GRPO updates leave gain on the table relative to one continuous run with
matched optimizer steps. We report this as a finding rather than discard
the control.

## Pass criterion summary (held-out 2000:2095, x4, n=384)

| check | value | pass? |
| --- | --- | --- |
| `mean(π6 − π0)` paired bootstrap 95% CI excludes zero | +1.174 [+0.923, +1.429] | PASS |
| `> max single-step gain` | cum=+1.174, max_step=+0.457 | PASS |
| `> mean(π_single − π0)` matched-compute | cum=+1.174, matched=+1.539 | MISS |

## Per-policy held-out evaluation

| policy | n | mean | ±95CI | median | %≥7 | %≥12 | broken | am3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| π0 | 384 | 8.09 | ±0.41 | 7.0 | 64% | 44% | 6% | 44% |
| π1 | 384 | 8.33 | ±0.42 | 7.0 | 64% | 44% | 5% | 44% |
| π2 | 384 | 8.24 | ±0.39 | 7.0 | 64% | 45% | 3% | 45% |
| π3 | 384 | 8.49 | ±0.37 | 7.0 | 66% | 46% | 1% | 46% |
| π4 | 384 | 8.76 | ±0.37 | 8.0 | 68% | 48% | 1% | 48% |
| π5 | 384 | 9.22 | ±0.37 | 12.0 | 70% | 50% | 0% | 50% |
| π6 | 384 | 9.26 | ±0.36 | 12.0 | 72% | 53% | 0% | 53% |
| π_single (192 single-stage) | 384 | 9.63 | ±0.33 | 12.0 | 77% | 60% | 0% | 60% |

## Paired step deltas (held-out, x4)

| comparison | paired_n | mean Δ | bootstrap 95% CI |
| --- | ---: | ---: | --- |
| π0 → π1 | 384 | +0.238 | [+0.140, +0.335] |
| π1 → π2 | 384 | -0.087 | [-0.203, +0.039] |
| π2 → π3 | 384 | +0.250 | [+0.109, +0.400] |
| π3 → π4 | 384 | +0.269 | [+0.132, +0.412] |
| π4 → π5 | 384 | +0.457 | [+0.329, +0.601] |
| π5 → π6 | 384 | +0.047 | [-0.110, +0.214] |
| **π0 → π6 cumulative** | 384 | **+1.174** | **[+0.923, +1.429]** |

Cumulative > each single-step delta = pass condition (2).

## Matched-compute control

| comparison | paired_n | mean Δ | bootstrap 95% CI |
| --- | ---: | ---: | --- |
| π0 → π_single | 384 | +1.539 | [+1.257, +1.829] |
| π0 → π6 | 384 | +1.174 | [+0.935, +1.416] |

`mean(π6 − π0) > mean(π_single − π0)` = pass condition (3).

## Oracle regret (held-out)

| policy | oracle | mean(oracle − policy) | bootstrap 95% CI |
| --- | --- | ---: | --- |
| π0 | oracle_repair_only | -2.052 | [-2.865, -1.271] |
| π0 | oracle_am3_replace | +4.114 | [+3.342, +4.922] |
| π6 | oracle_repair_only | -3.608 | [-4.369, -2.841] |
| π6 | oracle_am3_replace | +2.558 | [+1.814, +3.331] |

Bounds π0's regret and shows π6 closes part (but not all) of the gap to the upper-bound oracle.

## Scaffolding ablation (bare prompt)

| comparison | paired_n | mean Δ | bootstrap 95% CI |
| --- | ---: | ---: | --- |
| π0_bare → π1_bare | 384 | +0.032 | [-0.044, +0.114] |

If this is much smaller than `π0 → π1` under full scaffolding, most of the GRPO gain reflects format/parse reliability under the scaffolded decision space, not novel editing capability.

## Broken-conditioned cumulative

| comparison | paired_n (non-broken π0) | mean Δ | bootstrap 95% CI |
| --- | ---: | ---: | --- |
| π0 → π6 | 362 | +0.903 | [+0.672, +1.135] |

If positive and 95% CI excludes zero, the policy improvement is not just "stop emitting destructive JSON."

## Training trajectory

Per-stage rollout summaries (from `report_training.py`) — reward, broken
rate, am3-rate, parse-OK rate per training step, plus the within-group reward
std as a GRPO advantage-signal proxy.

See `bash scripts/reproduce_reports.sh` for the rendered table.
