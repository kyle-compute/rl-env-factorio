"""Object-centric JSON action layer for Factorio rollouts."""
from __future__ import annotations

import argparse
import json
import math
from typing import Any

from harness import cmd_json

ACTION_LAYER_VERSION = "object_json"
OBJECT_PROMPT_VERSION = "agent_object_json"
OBJECT_PROMPT_VERSION_NO_DIAGNOSTICS = "agent_object_json_no_diagnostics"
OBJECT_PROMPT_VERSION_BARE = "agent_object_json_bare"
SCIENCE_RECIPE = "logistic-science-pack"
SCAFFOLDING_CHOICES = ("full", "bare")

ASSEMBLER_NAMES = {"assembling-machine-1", "assembling-machine-2", "assembling-machine-3"}
INSERTER_NAMES = {"inserter", "fast-inserter"}
BELT_NAMES = {"transport-belt", "fast-transport-belt", "express-transport-belt"}
POWER_NAMES = {"small-electric-pole"}
LEGAL_PLACE_ENTITIES = ASSEMBLER_NAMES | INSERTER_NAMES | BELT_NAMES | POWER_NAMES
SUPPORTED_RECIPES = {SCIENCE_RECIPE}
VALID_DIRECTIONS = {0, 2, 4, 6, 8, 10, 12, 14}
SUPPORTED_OPS = {"set_recipe", "replace", "place", "place_relative", "remove"}

OBJECT_JSON_PROMPT_TEMPLATE = """\
You are editing a Factorio factory to maximize logistic-science-pack production.

CURRENT STATE:
{state}

DIAGNOSTICS:
{diagnostics}

CURRENT PRODUCTION: {green_per_min:.2f} green-science/min

ACTION FORMAT:
Emit a JSON list only. No prose, markdown, bullets, or explanations.
Use at most 5 semantic edit operations.

COMMON OPERATIONS:
  {{"op":"set_recipe","target":"A1","recipe":"logistic-science-pack"}}
  {{"op":"replace","target":"A1","with":"assembling-machine-3","recipe":"logistic-science-pack"}}
  place_relative: use fields op, anchor, entity, dx, dy, direction. Set dx/dy to the missing slot offset shown in DIAGNOSTICS.

OTHER AVAILABLE OPERATIONS:
  Raw coordinate placement is available as op="place" with fields entity, x, y, direction.
  Removal is available as op="remove" with target or x,y.
  Do not use raw place/remove for normal starter repairs or assembler upgrades; replace and place_relative already handle those cases.

DIRECTIONS: 0=N, 4=E, 8=S, 12=W. Inserter direction = pickup side and drops to the opposite side.

OBJECT IDS:
  A* are assemblers. I* are inserters. C* are input chests. O* are output chests. P* are power poles. E* is other visible infrastructure.
  Object IDs are only targeting shortcuts. Raw coordinates are still available through place/remove.

SAFETY RULES:
  Do not remove chests, power poles, or E* infrastructure unless you are deliberately fixing a visible problem.
  Do not remove required inserters from occupied diagnostic slots.
  You may not place chests, infinity chests, or electric-energy-interfaces.
  Only place into a diagnostic slot when that slot says occupant=missing.
  If an assembler says powered=true, do not add a small-electric-pole for that assembler.
  Do not copy coordinates or targets from this prompt's schema examples; use CURRENT STATE or DIAGNOSTICS.

REPLACEMENT SEMANTICS:
  replace is atomic at the semantic level: it removes the target, places the replacement at the same coordinate, and sets the recipe for assemblers.
  You still decide which object to replace and which tier to use.

STARTER LAYOUT REPAIR RULES:
  The starter has ingredient chests west of a 3x3 assembler and an output chest east of it.
  For assembler center (x,y), west input inserters usually sit at (x-2,y-1) and (x-2,y+1).
  The east output inserter usually sits at (x+2,y).
  West-to-east inserters use direction 12.
  If the assembler has the wrong recipe, use set_recipe on the assembler ID.
  If a required inserter is visibly missing, use place_relative with that diagnostic slot's listed offset.
  If powered=false, use place_relative with entity="small-electric-pole" into every listed power_candidate slot with occupant=missing.
  If visible_layout_complete=true and powered=true, do not add/remove inserters or power poles for that assembler.
  If the visible layout is valid, same-center assembler tier upgrades are valid optimizations.

ENTITIES YOU MAY PLACE:
  assembling-machine-1, assembling-machine-2, assembling-machine-3
  inserter, fast-inserter
  transport-belt, fast-transport-belt, express-transport-belt
  small-electric-pole

RECIPE logistic-science-pack: 1 inserter + 1 transport-belt -> 1 science, 6s craft time. Higher-tier assemblers craft faster.

EXAMPLE (syntax only; use CURRENT STATE IDs, not this example blindly):
[
  {{"op":"replace","target":"A1","with":"assembling-machine-3","recipe":"logistic-science-pack"}}
]

Now emit your JSON edit list:"""


OBJECT_JSON_PROMPT_TEMPLATE_BARE = """\
You are editing a Factorio factory to maximize logistic-science-pack production.

CURRENT STATE:
{state}

DIAGNOSTICS:
{diagnostics}

CURRENT PRODUCTION: {green_per_min:.2f} green-science/min

ACTION FORMAT:
Emit a JSON list only. No prose, markdown, bullets, or explanations.
Use at most 5 semantic edit operations.

AVAILABLE OPERATIONS:
  set_recipe: fields op, target (an A* assembler), recipe.
  replace: fields op, target (any object), with (entity name), and recipe (when target is an assembler).
  place: fields op, entity, x, y, direction (raw coordinate placement).
  place_relative: fields op, anchor (an object id), entity, dx, dy, direction.
  remove: fields op and either target or x,y.

DIRECTIONS: 0=N, 4=E, 8=S, 12=W. Inserter direction = pickup side and drops to the opposite side.

OBJECT IDS:
  A* are assemblers. I* are inserters. C* are input chests. O* are output chests. P* are power poles. E* is other visible infrastructure.

ENTITIES YOU MAY PLACE:
  assembling-machine-1, assembling-machine-2, assembling-machine-3
  inserter, fast-inserter
  transport-belt, fast-transport-belt, express-transport-belt
  small-electric-pole

RECIPE logistic-science-pack: 1 inserter + 1 transport-belt -> 1 science, 6s craft time. Higher-tier assemblers craft faster.

Now emit your JSON edit list:"""


def _xy(entity: dict[str, Any]) -> tuple[int, int]:
    return math.floor(float(entity.get("x", 0))), math.floor(float(entity.get("y", 0)))


def _entity_sort_key(entity: dict[str, Any]) -> tuple[int, int, str, int, str]:
    x, y = _xy(entity)
    return x, y, str(entity.get("name") or ""), int(entity.get("dir") or 0), str(entity.get("recipe") or "")


def _prefix(entity: dict[str, Any]) -> str:
    entity_type = entity.get("type")
    name = entity.get("name")
    if entity_type == "assembling-machine":
        return "A"
    if entity_type == "inserter":
        return "I"
    if name == "steel-chest":
        return "O"
    if entity_type in {"container", "infinity-container"}:
        return "C"
    if entity_type == "electric-pole":
        return "P"
    if entity_type == "transport-belt":
        return "B"
    return "E"


def _prefix_order(prefix: str) -> int:
    order = {"A": 0, "I": 1, "C": 2, "O": 3, "P": 4, "B": 5, "E": 6}
    return order.get(prefix, 99)


def _local_powered(state: dict[str, Any], x: int, y: int) -> bool:
    for entity in state.get("entities") or []:
        if entity.get("name") != "small-electric-pole":
            continue
        ex, ey = _xy(entity)
        if abs(ex - x) <= 5 and abs(ey - y) <= 5:
            return True
    return False


def _debug_records(debug: dict[str, Any] | None, key: str) -> list[dict[str, Any]]:
    if not debug:
        return []
    value = debug.get(key)
    return list(value) if isinstance(value, list) else []


def _debug_map(debug: dict[str, Any] | None, key: str) -> dict[tuple[int, int], dict[str, Any]]:
    records = {}
    for record in _debug_records(debug, key):
        records[_xy(record)] = record
    return records


def build_object_index(state: dict[str, Any]) -> dict[str, Any]:
    """Build deterministic object IDs from visible physical state only."""
    entities = sorted(list(state.get("entities") or []), key=_entity_sort_key)
    counters: dict[str, int] = {}
    objects: list[dict[str, Any]] = []
    for entity in entities:
        prefix = _prefix(entity)
        counters[prefix] = counters.get(prefix, 0) + 1
        x, y = _xy(entity)
        obj = {
            "id": f"{prefix}{counters[prefix]}",
            "prefix": prefix,
            "name": entity.get("name"),
            "type": entity.get("type"),
            "raw_x": float(entity.get("x", 0)),
            "raw_y": float(entity.get("y", 0)),
            "x": x,
            "y": y,
            "direction": int(entity.get("dir") or 0),
            "recipe": entity.get("recipe"),
            "entity": dict(entity),
        }
        if entity.get("type") == "assembling-machine":
            obj["powered"] = _local_powered(state, x, y)
        objects.append(obj)
    objects.sort(key=lambda obj: (_prefix_order(str(obj["prefix"])), int(str(obj["id"])[1:]), obj["x"], obj["y"]))
    return {
        "version": ACTION_LAYER_VERSION,
        "objects": objects,
        "by_id": {str(obj["id"]): obj for obj in objects},
    }


def format_object_state(state: dict[str, Any]) -> str:
    index = build_object_index(state)
    objects = index["objects"]
    if not objects:
        return "OBJECTS:\n  (empty)"

    lines = ["OBJECTS:"]
    for obj in objects:
        obj_id = obj["id"]
        name = obj["name"]
        x = obj["x"]
        y = obj["y"]
        direction = obj["direction"]
        if obj["type"] == "assembling-machine":
            recipe = obj.get("recipe") or "none"
            powered = "true" if obj.get("powered") else "false"
            lines.append(f"  {obj_id}: {name} center=({x},{y}) direction={direction} recipe={recipe} powered={powered}")
        else:
            lines.append(f"  {obj_id}: {name} at=({x},{y}) direction={direction}")
    return "\n".join(lines)


def _object_at(object_index: dict[str, Any], x: int, y: int) -> dict[str, Any] | None:
    for obj in object_index.get("objects", []):
        if int(obj["x"]) == x and int(obj["y"]) == y:
            return obj
    return None


def _format_occupant(object_index: dict[str, Any], x: int, y: int) -> str:
    obj = _object_at(object_index, x, y)
    if obj is None:
        return "missing"
    return f"{obj['id']}/{obj['name']}"


def _format_bool(value: bool) -> str:
    return "true" if value else "false"


def _format_contents(contents: Any) -> str:
    if not isinstance(contents, dict) or not contents:
        return "empty_or_infinite"
    pairs = sorted((str(name), int(count)) for name, count in contents.items())
    return ",".join(f"{name}={count}" for name, count in pairs[:4])


def _slot_line(
    object_index: dict[str, Any],
    label: str,
    x: int,
    y: int,
    *,
    role: str,
    offset: tuple[int, int] | None = None,
    expected_direction: int | None = None,
    chest_debug: dict[str, Any] | None = None,
) -> str:
    occupant = _format_occupant(object_index, x, y)
    parts = [f"{label}=({x},{y})", f"role={role}", f"occupant={occupant}"]
    if offset is not None:
        parts.append(f"offset=({offset[0]},{offset[1]})")
    obj = _object_at(object_index, x, y)
    if expected_direction is not None:
        parts.append(f"expected_direction={expected_direction}")
    if obj is not None and obj.get("type") == "inserter":
        parts.append(f"direction={obj.get('direction')}")
    if chest_debug is not None:
        parts.append(f"contents={_format_contents(chest_debug.get('contents'))}")
    return "  " + " ".join(parts)


def format_diagnostics(state: dict[str, Any], debug: dict[str, Any] | None = None) -> str:
    object_index = build_object_index(state)
    assemblers = [obj for obj in object_index["objects"] if obj.get("type") == "assembling-machine"]
    if not assemblers:
        return "  no assemblers visible"

    chest_debug = _debug_map(debug, "chests")
    lines: list[str] = []
    for asm in assemblers:
        x, y = int(asm["x"]), int(asm["y"])
        recipe_ok = asm.get("recipe") == SCIENCE_RECIPE
        powered = bool(asm.get("powered"))
        required_inserter_slots = [
            ("input_inserter_1", x - 2, y - 1),
            ("input_inserter_2", x - 2, y + 1),
            ("output_inserter", x + 2, y),
        ]
        missing_required_slots = [name for name, sx, sy in required_inserter_slots if _object_at(object_index, sx, sy) is None]
        missing_text = ",".join(missing_required_slots) if missing_required_slots else "none"
        visible_layout_complete = not missing_required_slots
        power_text = "power_candidate_1,power_candidate_2" if not powered else "none"
        lines.append(
            f"  {asm['id']}: recipe_ok={_format_bool(recipe_ok)} powered={_format_bool(powered)} "
            f"visible_layout_complete={_format_bool(visible_layout_complete)} missing_required_slots={missing_text} "
            f"missing_power_slots={power_text} "
            "expected_layout=west_input_chests_and_inserters,east_output_chest_and_inserter"
        )
        lines.append(_slot_line(
            object_index,
            f"{asm['id']} input_chest_1",
            x - 3,
            y - 1,
            role="ingredient_source",
            offset=(-3, -1),
            chest_debug=chest_debug.get((x - 3, y - 1)),
        ))
        lines.append(_slot_line(
            object_index,
            f"{asm['id']} input_inserter_1",
            x - 2,
            y - 1,
            role="moves_ingredient_to_assembler",
            offset=(-2, -1),
            expected_direction=12,
        ))
        lines.append(_slot_line(
            object_index,
            f"{asm['id']} input_chest_2",
            x - 3,
            y + 1,
            role="ingredient_source",
            offset=(-3, 1),
            chest_debug=chest_debug.get((x - 3, y + 1)),
        ))
        lines.append(_slot_line(
            object_index,
            f"{asm['id']} input_inserter_2",
            x - 2,
            y + 1,
            role="moves_ingredient_to_assembler",
            offset=(-2, 1),
            expected_direction=12,
        ))
        lines.append(_slot_line(
            object_index,
            f"{asm['id']} output_inserter",
            x + 2,
            y,
            role="moves_science_to_output_chest",
            offset=(2, 0),
            expected_direction=12,
        ))
        lines.append(_slot_line(
            object_index,
            f"{asm['id']} output_chest",
            x + 3,
            y,
            role="science_output_sink",
            offset=(3, 0),
            chest_debug=chest_debug.get((x + 3, y)),
        ))
        if not powered:
            lines.append(_slot_line(
                object_index,
                f"{asm['id']} power_candidate_1",
                x - 2,
                y,
                role="can_power_assembler",
                offset=(-2, 0),
            ))
            lines.append(_slot_line(
                object_index,
                f"{asm['id']} power_candidate_2",
                x + 2,
                y - 2,
                role="can_power_assembler",
                offset=(2, -2),
            ))
    return "\n".join(lines)


def format_diagnostics_bare(state: dict[str, Any]) -> str:
    """Minimal diagnostics for the bare-scaffolding ablation: lists assemblers and what is missing,
    without enumerating per-slot coordinates, offsets, or expected directions. The policy must
    infer repair offsets from CURRENT STATE."""
    object_index = build_object_index(state)
    assemblers = [obj for obj in object_index["objects"] if obj.get("type") == "assembling-machine"]
    if not assemblers:
        return "  no assemblers visible"
    lines: list[str] = []
    for asm in assemblers:
        x, y = int(asm["x"]), int(asm["y"])
        recipe_ok = asm.get("recipe") == SCIENCE_RECIPE
        powered = bool(asm.get("powered"))
        slots = [
            ("input_inserter_1", x - 2, y - 1),
            ("input_inserter_2", x - 2, y + 1),
            ("output_inserter", x + 2, y),
        ]
        missing = [name for name, sx, sy in slots if _object_at(object_index, sx, sy) is None]
        missing_text = ",".join(missing) if missing else "none"
        lines.append(
            f"  {asm['id']}: tier={asm.get('name')} recipe_ok={_format_bool(recipe_ok)} "
            f"powered={_format_bool(powered)} missing_required_slots={missing_text}"
        )
    return "\n".join(lines)


def make_object_prompt(
    state: dict[str, Any],
    green_per_min: float,
    debug: dict[str, Any] | None = None,
    include_diagnostics: bool = True,
    scaffolding: str = "full",
) -> str:
    if scaffolding == "bare":
        return OBJECT_JSON_PROMPT_TEMPLATE_BARE.format(
            state=format_object_state(state),
            diagnostics=format_diagnostics_bare(state),
            green_per_min=green_per_min,
        )
    if scaffolding != "full":
        raise ValueError(f"unknown scaffolding mode: {scaffolding!r}; expected one of {SCAFFOLDING_CHOICES}")
    diagnostics = (
        format_diagnostics(state, debug)
        if include_diagnostics
        else "  diagnostics disabled; use CURRENT STATE only; generic offsets are input=(-2,-1),(-2,1), output=(2,0), power=(-2,0),(2,-2)"
    )
    return OBJECT_JSON_PROMPT_TEMPLATE.format(
        state=format_object_state(state),
        diagnostics=diagnostics,
        green_per_min=green_per_min,
    )


def _json_list_from_text(text: str, mode: str) -> tuple[list[Any] | None, str | None]:
    if mode == "strict":
        try:
            value = json.loads(text.strip())
        except json.JSONDecodeError as exc:
            return None, f"json_parse_error: {exc.msg}"
        if not isinstance(value, list):
            return None, "json_parse_error: top-level JSON value must be a list"
        return value, None

    if mode != "forgiving":
        raise ValueError(f"unknown semantic parser mode: {mode}")

    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char != "[":
            continue
        try:
            value, _ = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, list):
            return value, None
    return None, "json_parse_error: no JSON list found"


def parse_semantic_actions(text: str, max_actions: int = 5, mode: str = "strict") -> tuple[list[dict[str, Any]], dict[str, Any]]:
    value, error = _json_list_from_text(text, mode)
    meta: dict[str, Any] = {
        "parser_mode": mode,
        "parse_ok": False,
        "parse_error": error,
        "truncated": False,
        "n_parsed": 0,
    }
    if value is None:
        return [], meta
    if not all(isinstance(item, dict) for item in value):
        meta["parse_error"] = "json_parse_error: every action must be an object"
        return [], meta

    actions = [dict(item) for item in value]
    meta["n_parsed"] = len(actions)
    if len(actions) > max_actions:
        actions = actions[:max_actions]
        meta["truncated"] = True
    meta["parse_ok"] = True
    meta["parse_error"] = None
    return actions, meta


def _is_int(value: Any) -> bool:
    return type(value) is int


def _valid_direction(value: Any) -> bool:
    return _is_int(value) and int(value) in VALID_DIRECTIONS


def _lookup_object(object_index: dict[str, Any], object_id: Any) -> dict[str, Any] | None:
    if not isinstance(object_id, str):
        return None
    return object_index.get("by_id", {}).get(object_id)


def _valid_recipe(value: Any) -> bool:
    return isinstance(value, str) and value in SUPPORTED_RECIPES


def _occupied_at(object_index: dict[str, Any], x: int, y: int) -> bool:
    return any(int(obj["x"]) == x and int(obj["y"]) == y for obj in object_index.get("objects", []))


def validate_semantic_action(action: dict[str, Any], object_index: dict[str, Any]) -> tuple[bool, str | None]:
    op = action.get("op")
    if not isinstance(op, str) or op not in SUPPORTED_OPS:
        return False, "unknown_op"

    if op == "set_recipe":
        target = _lookup_object(object_index, action.get("target"))
        if target is None or target.get("type") != "assembling-machine":
            return False, "bad_target"
        if not _valid_recipe(action.get("recipe")):
            return False, "bad_recipe"
        return True, None

    if op == "replace":
        target = _lookup_object(object_index, action.get("target"))
        if target is None:
            return False, "bad_target"
        replacement = action.get("with")
        if not isinstance(replacement, str) or replacement not in LEGAL_PLACE_ENTITIES:
            return False, "bad_entity"
        target_type = target.get("type")
        if target_type == "assembling-machine":
            if replacement not in ASSEMBLER_NAMES:
                return False, "bad_entity"
            if not _valid_recipe(action.get("recipe")):
                return False, "bad_recipe"
            return True, None
        if target_type == "inserter":
            return (True, None) if replacement in INSERTER_NAMES else (False, "bad_entity")
        if target_type == "transport-belt":
            return (True, None) if replacement in BELT_NAMES else (False, "bad_entity")
        if target_type == "electric-pole":
            return (True, None) if replacement in POWER_NAMES else (False, "bad_entity")
        return False, "bad_target"

    if op == "place":
        entity = action.get("entity")
        if not isinstance(entity, str) or entity not in LEGAL_PLACE_ENTITIES:
            return False, "bad_entity"
        if not (_is_int(action.get("x")) and _is_int(action.get("y"))):
            return False, "bad_coordinate"
        if not _valid_direction(action.get("direction")):
            return False, "bad_direction"
        if _occupied_at(object_index, int(action["x"]), int(action["y"])):
            return False, "collision"
        return True, None

    if op == "place_relative":
        anchor = _lookup_object(object_index, action.get("anchor"))
        if anchor is None:
            return False, "bad_anchor"
        entity = action.get("entity")
        if not isinstance(entity, str) or entity not in LEGAL_PLACE_ENTITIES:
            return False, "bad_entity"
        if not (_is_int(action.get("dx")) and _is_int(action.get("dy"))):
            return False, "bad_coordinate"
        if not _valid_direction(action.get("direction")):
            return False, "bad_direction"
        x = int(anchor["x"]) + int(action["dx"])
        y = int(anchor["y"]) + int(action["dy"])
        if _occupied_at(object_index, x, y):
            return False, "collision"
        return True, None

    if op == "remove":
        if "target" in action:
            return (True, None) if _lookup_object(object_index, action.get("target")) is not None else (False, "bad_target")
        if _is_int(action.get("x")) and _is_int(action.get("y")):
            return True, None
        return False, "bad_coordinate"

    return False, "unknown_op"


def expand_semantic_action(action: dict[str, Any], object_index: dict[str, Any]) -> list[str]:
    ok, label = validate_semantic_action(action, object_index)
    if not ok:
        raise ValueError(label or "invalid_action")

    op = action["op"]
    def remove_command(target: dict[str, Any]) -> str:
        if target.get("type") == "assembling-machine":
            return f"/trial_remove {target['x']} {target['y']}"
        return f"/trial_remove {target['raw_x']:g} {target['raw_y']:g}"

    if op == "set_recipe":
        target = _lookup_object(object_index, action["target"])
        assert target is not None
        return [f"/trial_recipe {target['x']} {target['y']} {action['recipe']}"]

    if op == "replace":
        target = _lookup_object(object_index, action["target"])
        assert target is not None
        replacement = action["with"]
        commands = [
            remove_command(target),
            f"/trial_place {replacement} {target['x']} {target['y']} {target['direction']}",
        ]
        if target.get("type") == "assembling-machine":
            commands.append(f"/trial_recipe {target['x']} {target['y']} {action['recipe']}")
        return commands

    if op == "place":
        return [f"/trial_place {action['entity']} {action['x']} {action['y']} {action['direction']}"]

    if op == "place_relative":
        anchor = _lookup_object(object_index, action["anchor"])
        assert anchor is not None
        x = int(anchor["x"]) + int(action["dx"])
        y = int(anchor["y"]) + int(action["dy"])
        return [f"/trial_place {action['entity']} {x} {y} {action['direction']}"]

    if op == "remove":
        if "target" in action:
            target = _lookup_object(object_index, action["target"])
            assert target is not None
            return [remove_command(target)]
        return [f"/trial_remove {action['x']} {action['y']}"]

    raise ValueError("unknown_op")


def _result_failure_label(command: str, result: dict[str, Any], exception: str | None = None) -> str:
    error = str(exception or result.get("error") or "")
    if "collision" in error:
        return "collision"
    if "bad entity" in error:
        return "bad_entity"
    if "no assembler" in error:
        return "no_assembler"
    if command.startswith("/trial_recipe"):
        return "bad_recipe" if error else "no_assembler"
    if "usage" in error:
        return "bad_coordinate"
    return "simulator_failure"


def _apply_low_level_command(client: Any, command: str) -> dict[str, Any]:
    try:
        result = cmd_json(client, command)
    except Exception as exc:  # noqa: BLE001 - preserve simulator exception text in rollout logs.
        return {
            "action": command,
            "ok": False,
            "error": str(exc),
            "failure_label": "simulator_failure",
        }

    ok = bool(result.get("ok") is True or result.get("removed", 0) > 0 or result.get("unit_number") is not None)
    row = {"action": command, "ok": ok, "result": result}
    if not ok:
        row["failure_label"] = _result_failure_label(command, result)
    return row


def apply_semantic_actions(client: Any, state: dict[str, Any], actions: list[dict[str, Any]]) -> dict[str, Any]:
    object_index = build_object_index(state)
    semantic_results: list[dict[str, Any]] = []
    expanded_actions: list[str] = []
    applied_expanded_actions: list[str] = []
    expanded_results: list[dict[str, Any]] = []
    n_semantic_ok = 0
    n_semantic_fail = 0

    for idx, action in enumerate(actions):
        ok, failure_label = validate_semantic_action(action, object_index)
        if not ok:
            n_semantic_fail += 1
            semantic_results.append({
                "idx": idx,
                "action": action,
                "ok": False,
                "failure_label": failure_label,
                "expanded_actions": [],
                "expanded_action_results": [],
            })
            continue

        planned = expand_semantic_action(action, object_index)
        expanded_actions.extend(planned)
        op_results: list[dict[str, Any]] = []
        op_ok = True
        failure = None
        for command in planned:
            applied_expanded_actions.append(command)
            result = _apply_low_level_command(client, command)
            expanded_results.append(result)
            op_results.append(result)
            if not result.get("ok"):
                op_ok = False
                failure = result.get("failure_label") or "simulator_failure"
                break

        if op_ok:
            n_semantic_ok += 1
        else:
            n_semantic_fail += 1
        semantic_results.append({
            "idx": idx,
            "action": action,
            "ok": op_ok,
            "failure_label": failure,
            "expanded_actions": planned,
            "expanded_action_results": op_results,
        })

    n_expanded_ok = sum(1 for result in expanded_results if result.get("ok"))
    n_expanded_fail = sum(1 for result in expanded_results if not result.get("ok"))
    return {
        "object_index_version": ACTION_LAYER_VERSION,
        "semantic_action_results": semantic_results,
        "expanded_actions": expanded_actions,
        "applied_expanded_actions": applied_expanded_actions,
        "expanded_action_results": expanded_results,
        "n_semantic_actions": len(actions),
        "n_semantic_ok": n_semantic_ok,
        "n_semantic_fail": n_semantic_fail,
        "n_expanded_actions": len(applied_expanded_actions),
        "n_expanded_planned": len(expanded_actions),
        "n_expanded_ok": n_expanded_ok,
        "n_expanded_fail": n_expanded_fail,
    }


def _synthetic_state() -> dict[str, Any]:
    return {
        "entities": [
            {"name": "assembling-machine-2", "type": "assembling-machine", "x": 0, "y": 0, "dir": 0, "recipe": SCIENCE_RECIPE},
            {"name": "inserter", "type": "inserter", "x": -2, "y": -1, "dir": 12},
            {"name": "infinity-chest", "type": "infinity-container", "x": -3, "y": -1, "dir": 0},
            {"name": "steel-chest", "type": "container", "x": 3, "y": 0, "dir": 0},
            {"name": "small-electric-pole", "type": "electric-pole", "x": -2, "y": 0, "dir": 0},
        ]
    }


def selftest() -> None:
    state = _synthetic_state()
    index = build_object_index(state)
    assert "A1" in index["by_id"]

    set_recipe = {"op": "set_recipe", "target": "A1", "recipe": SCIENCE_RECIPE}
    assert validate_semantic_action(set_recipe, index) == (True, None)
    assert expand_semantic_action(set_recipe, index) == ["/trial_recipe 0 0 logistic-science-pack"]

    am2 = {"op": "replace", "target": "A1", "with": "assembling-machine-2", "recipe": SCIENCE_RECIPE}
    assert validate_semantic_action(am2, index) == (True, None)
    assert expand_semantic_action(am2, index) == [
        "/trial_remove 0 0",
        "/trial_place assembling-machine-2 0 0 0",
        "/trial_recipe 0 0 logistic-science-pack",
    ]

    text = '[{"op":"replace","target":"A1","with":"assembling-machine-3","recipe":"logistic-science-pack"}]'
    actions, meta = parse_semantic_actions(text, mode="strict")
    assert meta["parse_ok"] is True
    assert validate_semantic_action(actions[0], index) == (True, None)
    assert expand_semantic_action(actions[0], index) == [
        "/trial_remove 0 0",
        "/trial_place assembling-machine-3 0 0 0",
        "/trial_recipe 0 0 logistic-science-pack",
    ]

    inserter = {"op": "replace", "target": "I1", "with": "fast-inserter"}
    assert validate_semantic_action(inserter, index) == (True, None)
    assert expand_semantic_action(inserter, index) == ["/trial_remove -2 -1", "/trial_place fast-inserter -2 -1 12"]

    relative = {"op": "place_relative", "anchor": "A1", "entity": "inserter", "dx": 2, "dy": 1, "direction": 12}
    assert validate_semantic_action(relative, index) == (True, None)
    assert expand_semantic_action(relative, index) == ["/trial_place inserter 2 1 12"]

    invalid_entity = {"op": "place", "entity": "infinity-chest", "x": 5, "y": 5, "direction": 0}
    assert validate_semantic_action(invalid_entity, index) == (False, "bad_entity")

    collision = {"op": "place", "entity": "inserter", "x": 0, "y": 0, "direction": 12}
    assert validate_semantic_action(collision, index) == (False, "collision")

    bad_actions, bad_meta = parse_semantic_actions("```json\n[]\n```", mode="strict")
    assert bad_actions == [] and bad_meta["parse_ok"] is False
    forgiving_actions, forgiving_meta = parse_semantic_actions("```json\n[]\n```", mode="forgiving")
    assert forgiving_actions == [] and forgiving_meta["parse_ok"] is True
    invalid = {"op": "replace", "target": "Z9", "with": "assembling-machine-3", "recipe": SCIENCE_RECIPE}
    assert validate_semantic_action(invalid, index) == (False, "bad_target")
    print("action_layer selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selftest"])
    args = ap.parse_args()
    if args.mode == "selftest":
        selftest()


if __name__ == "__main__":
    main()
