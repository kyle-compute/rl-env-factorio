"""Deterministic script policies for seeded Factorio evaluations."""
from __future__ import annotations

import math
import json
from collections.abc import Callable
from typing import Any

from action_layer import build_object_index

SCIENCE_RECIPE = "logistic-science-pack"


def _xy(entity: dict[str, Any]) -> tuple[int, int]:
    return math.floor(float(entity.get("x", 0))), math.floor(float(entity.get("y", 0)))


def _entities(state: dict[str, Any]) -> list[dict[str, Any]]:
    return list(state.get("entities") or [])


def _has_entity_at(
    state: dict[str, Any],
    x: int,
    y: int,
    *,
    name: str | None = None,
    entity_type: str | None = None,
) -> bool:
    for entity in _entities(state):
        ex, ey = _xy(entity)
        if ex != x or ey != y:
            continue
        if name is not None and entity.get("name") != name:
            continue
        if entity_type is not None and entity.get("type") != entity_type:
            continue
        return True
    return False


def _local_powered(state: dict[str, Any], x: int, y: int) -> bool:
    for entity in _entities(state):
        if entity.get("name") != "small-electric-pole":
            continue
        ex, ey = _xy(entity)
        if abs(ex - x) <= 5 and abs(ey - y) <= 5:
            return True
    return False


def _finish_semantic(actions: list[dict[str, Any]]) -> str:
    return json.dumps(actions[:5], separators=(",", ":")) + "\n"


def oracle_noop_object_json(state: dict[str, Any]) -> str:
    del state
    return "[]\n"


def _first_assembler_object(state: dict[str, Any]) -> dict[str, Any] | None:
    index = build_object_index(state)
    assemblers = [obj for obj in index["objects"] if obj.get("type") == "assembling-machine"]
    return assemblers[0] if assemblers else None


def repair_semantic_actions(state: dict[str, Any]) -> list[dict[str, Any]]:
    asm = _first_assembler_object(state)
    if asm is None:
        return []

    x, y = int(asm["x"]), int(asm["y"])
    target = str(asm["id"])
    actions: list[dict[str, Any]] = []

    if asm.get("recipe") != SCIENCE_RECIPE:
        actions.append({"op": "set_recipe", "target": target, "recipe": SCIENCE_RECIPE})

    for dx, dy in [(-2, -1), (-2, 1), (2, 0)]:
        if not _has_entity_at(state, x + dx, y + dy, entity_type="inserter"):
            actions.append({"op": "place_relative", "anchor": target, "entity": "inserter", "dx": dx, "dy": dy, "direction": 12})

    if not _local_powered(state, x, y):
        for dx, dy in [(-2, 0), (2, -2)]:
            if not _has_entity_at(state, x + dx, y + dy):
                actions.append({"op": "place_relative", "anchor": target, "entity": "small-electric-pole", "dx": dx, "dy": dy, "direction": 0})

    return actions


def oracle_repair_only_object_json(state: dict[str, Any]) -> str:
    return _finish_semantic(repair_semantic_actions(state))


def _replace_assembler_semantic(state: dict[str, Any], machine: str) -> str:
    asm = _first_assembler_object(state)
    if asm is None:
        return oracle_repair_only_object_json(state)

    target = str(asm["id"])
    actions: list[dict[str, Any]] = []
    if asm.get("name") != machine:
        actions.append({"op": "replace", "target": target, "with": machine, "recipe": SCIENCE_RECIPE})
    else:
        actions.append({"op": "set_recipe", "target": target, "recipe": SCIENCE_RECIPE})
    actions.extend(action for action in repair_semantic_actions(state) if action.get("op") != "set_recipe")
    return _finish_semantic(actions)


def oracle_am2_replace_object_json(state: dict[str, Any]) -> str:
    return _replace_assembler_semantic(state, "assembling-machine-2")


def oracle_am3_replace_object_json(state: dict[str, Any]) -> str:
    return _replace_assembler_semantic(state, "assembling-machine-3")


ORACLES_OBJECT_JSON: dict[str, Callable[[dict[str, Any]], str]] = {
    "oracle_noop": oracle_noop_object_json,
    "oracle_repair_only": oracle_repair_only_object_json,
    "oracle_am2_replace": oracle_am2_replace_object_json,
    "oracle_am3_replace": oracle_am3_replace_object_json,
    "oracle_noop_object_json": oracle_noop_object_json,
    "oracle_repair_only_object_json": oracle_repair_only_object_json,
    "oracle_am2_replace_object_json": oracle_am2_replace_object_json,
    "oracle_am3_replace_object_json": oracle_am3_replace_object_json,
}


def get_oracle(name: str, action_layer: str = "object_json") -> Callable[[dict[str, Any]], str]:
    if action_layer != "object_json":
        raise ValueError(f"unknown action_layer {action_layer!r}; only 'object_json' is supported")
    try:
        return ORACLES_OBJECT_JSON[name]
    except KeyError as exc:
        known = ", ".join(sorted(ORACLES_OBJECT_JSON))
        raise ValueError(f"unknown oracle script {name!r}; known scripts: {known}") from exc
