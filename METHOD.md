# Method

## Task

The model edits a Factorio floorplan to maximize logistic-science-pack
production. Each scenario seed produces a deterministic starter layout: a
single assembling-machine-{1,2} producing (or nearly producing) green science,
sourced from infinity-chests for inserter+belt inputs and an output chest at
the east edge. The seed varies position offset, assembler tier, inserter
speed, recipe correctness, missing inserters, and missing local power so that
different repair/upgrade strategies are required across seeds.

Reward is the simulator-measured `green_per_min` rate after **10800 ticks
(3 minutes of game time at 64× speed)** following the model's edits. There is
no shaping; the trainer sees only the terminal rate.

## Baseline policy π0

`google/gemma-4-E2B-it`, ~5B params bf16. Apache-2.0 licensed and ungated, so
many parallel rollouts are cheap. The base model is measurably suboptimal: on
held-out seeds it averages a low single-digit green/min (often emitting empty
edits or producing JSON that fails the strict semantic parser), while a
hand-built oracle that swaps to assembling-machine-3 reaches ≈12 green/min.

## Environment

A headless Factorio 2.0 server with the `mod/trial/` mod exposes RCON
commands:

- `/trial_state` — JSON dump of every entity in the build area.
- `/trial_stats` — current `green_per_min` and cumulative output count.
- `/trial_debug` — per-slot diagnostics (chest contents, inserter pickup/drop, power status).
- `/trial_place name x y dir`, `/trial_remove x y`, `/trial_recipe x y recipe` — primitive edits.
- `/trial_reset_seed N` — wipe the build area and rebuild the starter for seed `N` (deterministic).
- `/trial_speed`, `/trial_pause` — control simulation pace.

Training and evaluation share the same harness path: every command goes
through the same parser, apply, and tick loop.

## Splits (locked day zero)

- Train: scenario seeds **0:255** (used by GRPO).
- Held-out: scenario seeds **2000:2095** (96 seeds × 4 samples = n=384, untouched until final evaluation).

The 1000:1095 range is unused. Each seed maps to a unique layout via the mod's
`scenario_from_seed` so the splits are mutually disjoint.

## Action layer: `object_json`

The prompt presents an indexed object table (`A1, A2, … I1, I2, …`) built from
the visible state. The model emits a JSON list of up to 5 semantic edits:

- `{"op":"set_recipe","target":"A1","recipe":"logistic-science-pack"}`
- `{"op":"replace","target":"A1","with":"assembling-machine-3","recipe":"logistic-science-pack"}`
- `{"op":"place_relative","anchor":"A1","entity":"inserter","dx":-2,"dy":-1,"direction":12}`
- `{"op":"place","entity":"inserter","x":-2,"y":-1,"direction":12}`
- `{"op":"remove","target":"I3"}`

Each semantic edit expands to one or more low-level RCON commands. The
applier is atomic at the semantic level: a `replace` either fully applies
(remove + place + set_recipe) or rolls back. Invalid actions (bad target,
collision, malformed JSON) are dropped without partial credit.

The prompt scaffolding has a **full** mode (the default) with starter-layout
repair rules, per-assembler diagnostic slots, and explicit power-pole
candidates, and a **bare** mode with only the action format and entity list.
The bare mode is used as an ablation (`π1_bare`) to bound the GRPO claim to
the scaffolded decision space.

## Reward

Outcome only: `R(π, seed) = green_per_min after 10800 ticks following π's
edits on seed`. No partial credit, no parse-rate bonus, no length penalty.
Failed parses or destructive edits route to a low or zero reward through the
simulator state.

## Training: GRPO via TRL

- Optimizer: TRL `GRPOTrainer`, loss type `grpo`, ε=0.2, β (KL coefficient)=0.02.
- Group size = 4. Each prompt produces 4 completions; advantages are within-group standardized.
- LoRA: rank 16, α=32, dropout 0.05, scoped to language-model attention/MLP linears (Gemma 4 has non-text towers that we leave frozen).
- Learning rate 5e-6, bf16, gradient checkpointing, no warmup.
- Generation: temperature 1.1, top-p 0.95, max_new_tokens 192.
- Stages: T = 6, each stage runs 32 optimizer steps starting from the previous stage's adapter. The base model is the same across stages; only the LoRA adapter advances.

In parallel, two pre-registered controls are produced from π0:

- `π_single`: 192-step single-stage adapter (matched total compute with π1..π6).
- `π1_bare`: 32-step adapter under the bare prompt scaffolding.

Each scenario seed in 0:255 is visited at most a handful of times across all
6 stages (32 steps × 1 prompt-per-step under shuffled epoch ordering).

## Parallel rollouts

Training and evaluation use a `ServerPool` of N=4 Factorio workers on RCON
ports 27015..27018, each with its own `--write-data` directory. The 4
generations within a GRPO group dispatch across the 4 workers via
`ThreadPoolExecutor`. Eval batches K completions then dispatches them across
workers similarly. The single Factorio simulation is single-threaded; running
4 servers in parallel saturates ~5–6 cores of a 9950X and roughly doubles
end-to-end throughput (the GPU portion is unchanged).

## Evaluation

For each policy, run x4 samples per held-out seed (n=384) under the *same*
prompt as training (full scaffolding, full diagnostics). The bare-prompt
ablation evaluates π0 and π1_bare under bare scaffolding instead. Oracles
(`oracle_am3_replace`, `oracle_repair_only`) are deterministic, single-sample
on the held-out range.

Generation seed is `effective = 9300 + scenario*1009 + sample_idx`. This is
deterministic so the (seed, sample_idx) keys align across policies for paired
analysis.

## Pass criterion

On the held-out range, all three must hold:

1. `mean(π6 − π0)` paired bootstrap 95% CI excludes zero.
2. `mean(π6 − π0) > max_t mean(π_t − π_{t-1})`.
3. `mean(π6 − π0) > mean(π_single − π0)` (matched-compute control).

(1) is the core "improvement exists" criterion. (2) is the OA's "cumulative
exceeds best single-step" requirement. (3) rules out "more compute alone
explains it."

## Limitations (intrinsic scope)

- The full prompt encodes most of the optimal-edit decision tree (where to
  place inserters, what entities to use, when to replace tiers). The
  contribution of GRPO is mostly in **reliably emitting valid JSON for the
  decision the prompt already implies**, not in discovering the decision. The
  bare-prompt ablation bounds this: training under bare scaffolding produces
  weaker gains, indicating most of π0's headroom is parse/format reliability.
- A large fraction of π0's reward distribution is dominated by "broken"
  outputs (destructive JSON that wrecks the layout). The
  broken-conditioned report (rollouts where π0 was *not* broken) tests
  whether the cumulative gain survives after excluding that failure mode.
- `oracle_am3_replace` regret stays positive even at π6: the policy does not
  reliably produce the optimal AM3 replacement. The claim is "policy
  improvement exists," not "the policy approaches the oracle."
- Single base model, single action layer, single environment. Generalization
  to other entity types or other recipes is out of scope.
