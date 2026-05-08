# Work Trial: Iterated Policy Improvement for Increasing Factorio Green Science Output

## Objective

Design and implement a small research prototype showing **iterated policy improvement** for a language model on a **real Factorio green science optimization task**.

The core idea is to start with a cheap baseline language model that is measurably suboptimal at editing Factorio factory floorplans, then show that repeated policy improvement can produce policies that achieve higher green science output over time.

This trial is motivated by:

- **Sutton & Barto §4.2–4.3**: policy improvement and policy iteration
- **DeepSeekMath**: outcome-based RL for language models, with clean separation between rollout generation and terminal scoring

---

## Research Questions

The submission addresses the following three questions.

### 1. Existence of policy improvement

Using the spirit of the policy improvement theorem from Sutton & Barto §4.2, can an **improved policy** be constructed over a simple but real pretext task involving Factorio green science production?

In other words: empirical improvement of a baseline policy in a setting where the model edits or constructs Factorio floorplans.

### 2. Finding a measurable baseline

We want a program which **increases output of Factorio green science**, optimal style.

To make the research and design tractable, identify:

- a **baseline policy** in the form of a cheap, fast, easy-to-serve language model,
- a representation of **Factorio floorplans** that the model can act on,
- an environment in which the model's **floorplan edits** can be measured.

A major part of the task is showing that:

- the baseline is not already optimal,
- its edits can be evaluated at all,
- there exist green-science-producing floorplans that are better than what the baseline policy typically produces.

### 3. Iterated improvement

Use a DeepSeekMath-style outcome-based training loop, together with a Factorio harness and the policy-improvement framing from Sutton & Barto §4.2–4.3, to improve the policy over multiple iterations.

The target result is that the best final policy after several rounds of improvement has a **greater total reward improvement** than any individual iteration step alone.

Concretely, given a policy sequence π0, π1, π2, …, πT, the final gain
  E[R(πT)] − E[R(π0)]
should be substantially larger than any single-step gain
  E[R(πt)] − E[R(πt−1)].

A real experimental attempt is required (no formal proof needed).

---

## Task Definition

The task is to build a system in which a language model proposes or executes **edits to Factorio floorplans** with the goal of **increasing green science output**.

The model acts through a **tool-calling harness** or comparable API layer. Examples include: a Factorio mod exposing structured actions, a headless Factorio server, an RCON bridge, a REPL-like API, a blueprint-editing interface.

The model should not simply answer once in free text. It should interact with an environment that allows iterative construction or editing.

Examples of actions: place entity, remove entity, rotate entity, set recipe, connect belts/inserters, inspect local state, inspect production statistics, submit blueprint edits, advance simulation, reset scenario.

The scenario may be simplified aggressively, but the environment should remain recognizably **Factorio**.

---

## Baseline Policy

A cheap, fast model that is easy to run for many rollouts and is clearly not already optimal on the task. Examples: Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct, Llama 3.x small instruct, Phi-class small models.

Baseline must be:

- capable enough to participate in the task,
- weak enough that real improvement is possible,
- measurable under the chosen environment and reward.

---

## Required Method

A method in the spirit of **DeepSeekMath**.

Pipeline:

1. sample trajectories from the current policy,
2. allow the policy to iteratively edit Factorio floorplans through the harness,
3. compute terminal reward separately,
4. improve the policy using outcome-based updates,
5. repeat for multiple iterations.

Acceptable approximations: GRPO-style grouped relative updates, PPO-style updates, best-of-N filtered fine-tuning, outcome-weighted behavioral cloning, or another clearly justified policy-improvement method.

---

## How this submission addresses the criterion

- **Baseline**: `google/gemma-4-E2B-it` (~5B params bf16, Apache-2.0, ungated). Demonstrably suboptimal: produces empty edits or repair-only edits on most seeds, leaving the assembling-machine-2 starter layout intact.
- **Environment**: headless Factorio 2.0 + custom mod (`mod/trial/`) exposing RCON commands `/trial_state`, `/trial_stats`, `/trial_apply`, `/trial_run_ticks`, `/trial_reset_seed`. Reward is green-science-pack production rate (`green_per_min`) measured over a 10800-tick (3-minute) horizon at 64× speed.
- **Action representation**: `object_json` — a compact JSON list of semantic edits (`replace`, `set_recipe`, `add_inserter`, etc.) keyed against an indexed object table the model sees in the prompt. Strict parser; out-of-spec edits are dropped without partial credit.
- **Method**: GRPO (TRL `GRPOTrainer`) with rank-16 LoRA, group_size=4, lr=5e-6, KL=0.02, ε=0.2, temp=1.1. Outcome-based: reward depends only on the final `green_per_min`, no shaping.
- **Iteration**: T=6 stages of 32 GRPO steps each. Each πt initialised from π(t-1).
- **Pass criterion**: cumulative gain `E[R(π6) − R(π0)]` on held-out seeds (a) has 95% bootstrap CI excluding zero, (b) exceeds the largest single-step gain in the trajectory, (c) exceeds the matched-compute single-stage control `π_single` (192 steps from π0).
