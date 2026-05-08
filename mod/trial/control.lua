-- Trial harness mod.
-- Exposes RCON-callable commands for: stats, tick, speed, pause/unpause,
-- entity place/remove, recipe set, reset, world-state inspection.
-- on_init builds a deliberately suboptimal green-science setup once.

local CFG = {
  build_area   = { x1 = -40, y1 = -20, x2 = 40, y2 = 20 },
  science      = "logistic-science-pack",
}

local function emit(t)
  rcon.print(helpers.table_to_json(t))
end

local function science_stats()
  return game.forces.player.get_item_production_statistics(game.surfaces[1])
end

local function clear_area()
  local s = game.surfaces[1]
  local area = {{CFG.build_area.x1, CFG.build_area.y1}, {CFG.build_area.x2, CFG.build_area.y2}}
  for _, e in pairs(s.find_entities_filtered{area = area}) do
    if e.valid and e.name ~= "character" and e.type ~= "resource" then
      e.destroy()
    end
  end
  for _, t in pairs(s.find_tiles_filtered{area = area, name = {"water", "deepwater"}}) do
    s.set_tiles({{name = "landfill", position = {t.position.x, t.position.y}}})
  end
end

local function scenario_from_seed(seed)
  seed = math.floor(tonumber(seed) or 0)
  -- Keep every layout solvable by the same west-input/east-output oracle while
  -- making seed ranges genuinely layout-diverse.  One layout_id covers the full
  -- set of issue variants at a shared offset; higher bits vary speed/tier/slot.
  local variant = seed % 8
  local layout_id = math.floor(seed / 8)
  local x_idx = layout_id % 15
  local y_idx = math.floor(layout_id / 15) % 9
  local fast_idx = math.floor(layout_id / 3) % 2
  local tier_idx = math.floor(layout_id / 5) % 2
  local missing_slot_idx = math.floor(layout_id / 7) % 2
  local source_y_idx = math.floor(layout_id / (15 * 9)) % 3
  local dx = -28 + (4 * x_idx)
  local dy = -12 + (3 * y_idx)
  local source_y = -2 + (2 * source_y_idx)
  local issue_names = {
    [2] = "missing_output_inserter",
    [3] = "missing_transport_input_inserter",
    [4] = "wrong_recipe",
    [5] = "missing_local_power",
  }
  local assembler = (tier_idx == 1) and "assembling-machine-2" or "assembling-machine-1"
  local fast_inserters = (fast_idx == 1)
  if variant == 0 then assembler = "assembling-machine-1"; fast_inserters = false end
  if variant == 1 then assembler = "assembling-machine-2"; fast_inserters = false end
  if variant == 6 then assembler = "assembling-machine-1"; fast_inserters = true end
  if variant == 7 then assembler = "assembling-machine-2"; fast_inserters = true end
  local missing_slot = (missing_slot_idx == 0) and "bottom" or "top"
  local tier_name = (assembler == "assembling-machine-2") and "am2" or "am1"
  local speed_name = fast_inserters and "fast" or "slow"
  local issue_name = issue_names[variant] or "full"
  local name = issue_name .. "_" .. tier_name .. "_" .. speed_name
  if variant == 3 then name = name .. "_missing_" .. missing_slot end
  return {
    seed = seed,
    layout_id = layout_id,
    variant = variant,
    name = name,
    dx = dx,
    dy = dy,
    x_idx = x_idx,
    y_idx = y_idx,
    source_y = source_y,
    assembler = assembler,
    recipe = (variant == 4) and "iron-gear-wheel" or CFG.science,
    missing_output = variant == 2,
    missing_transport_input = variant == 3,
    missing_transport_slot = missing_slot,
    missing_power = variant == 5,
    fast_inserters = fast_inserters,
  }
end

local function pos(sc, x, y)
  return {sc.dx + x, sc.dy + y}
end

local function build_starter(seed)
  local sc = scenario_from_seed(seed)
  local s = game.surfaces[1]
  local f = game.forces.player

  storage.scenario_seed = sc.seed
  storage.scenario_variant = sc.variant
  storage.scenario_name = sc.name
  storage.scenario_dx = sc.dx
  storage.scenario_dy = sc.dy
  storage.scenario_layout_id = sc.layout_id
  storage.scenario_x_idx = sc.x_idx
  storage.scenario_y_idx = sc.y_idx
  storage.scenario_source_y = sc.source_y

  -- infinite power: EEI + a small pole next to the assembler so the supply-area covers everything
  local eei = s.create_entity{name = "electric-energy-interface", position = pos(sc, -8, sc.source_y), force = f}
  if eei then
    eei.power_production = 10000000
    eei.electric_buffer_size = 10000000
  end
  s.create_entity{name = "small-electric-pole", position = pos(sc, -7, sc.source_y), force = f}
  if not sc.missing_power then
    s.create_entity{name = "small-electric-pole", position = pos(sc, -2, 0), force = f}
    s.create_entity{name = "small-electric-pole", position = pos(sc, 2, -2), force = f}
  end

  -- infinity chests as input sources (skip the upstream supply chain entirely
  -- so the trial focuses on assembly throughput, not raw mining)
  local c1 = s.create_entity{name = "infinity-chest", position = pos(sc, -3, -1), force = f}
  c1.infinity_container_filters = {{name = "inserter", count = 50, mode = "exactly", index = 1}}
  local c2 = s.create_entity{name = "infinity-chest", position = pos(sc, -3, 1), force = f}
  c2.infinity_container_filters = {{name = "transport-belt", count = 50, mode = "exactly", index = 1}}

  -- input inserters (yellow, slow on purpose).
  -- In Factorio 2.0 inserter `direction` is the PICKUP side — so to pick from the
  -- west chest and drop east into the assembler, direction = west (12).
  local input_inserter = sc.fast_inserters and "fast-inserter" or "inserter"
  if not (sc.missing_transport_input and sc.missing_transport_slot == "top") then
    s.create_entity{name = input_inserter, position = pos(sc, -2, -1), direction = defines.direction.west, force = f}
  end
  if not (sc.missing_transport_input and sc.missing_transport_slot == "bottom") then
    s.create_entity{name = input_inserter, position = pos(sc, -2, 1), direction = defines.direction.west, force = f}
  end

  -- single assembler making or nearly making green science; seeded variants keep edits learnable.
  local asm = s.create_entity{name = sc.assembler, position = pos(sc, 0, 0), force = f}
  asm.set_recipe(sc.recipe)

  -- output inserter at (2,0): assembler edge at x=1 is WEST of it, chest at x=3 is EAST.
  -- We want pickup=assembler (west), drop=chest (east), so direction = west.
  if not sc.missing_output then
    local output_inserter = sc.fast_inserters and "fast-inserter" or "inserter"
    s.create_entity{name = output_inserter, position = pos(sc, 2, 0), direction = defines.direction.west, force = f}
  end
  s.create_entity{name = "steel-chest", position = pos(sc, 3, 0), force = f}
end

local function init_world()
  local f = game.forces.player
  f.research_all_technologies()
  f.chart(game.surfaces[1], {{-60, -60}, {60, 60}})
  -- disable biters in case freeplay placed any
  game.forces.enemy.kill_all_units()
  for _, e in pairs(game.surfaces[1].find_entities_filtered{force = "enemy"}) do e.destroy() end
  clear_area()
  build_starter(0)
  storage.initialized = true
end

script.on_init(function()
  init_world()
  game.autosave_enabled = false
end)

script.on_configuration_changed(function()
  if not storage.initialized then init_world() end
  game.autosave_enabled = false
end)

-- ============================ commands ============================

commands.add_command("trial_stats", "current green science production rate", function(cmd)
  local stats = science_stats()
  local rate = stats.get_flow_count{
    name = CFG.science, category = "input",
    precision_index = defines.flow_precision_index.one_minute,
  }
  local total = stats.get_input_count(CFG.science)
  emit({tick = game.tick, green_per_min = rate, green_total = total})
end)

commands.add_command("trial_tick", "current tick", function(cmd)
  rcon.print(tostring(game.tick))
end)

commands.add_command("trial_speed", "set game.speed", function(cmd)
  local n = tonumber(cmd.parameter) or 1
  game.speed = n
  emit({ok = true, speed = n})
end)

commands.add_command("trial_pause", "1=pause 0=unpause", function(cmd)
  local p = (cmd.parameter == "1")
  game.tick_paused = p
  emit({ok = true, paused = p})
end)

local function parse_args(s)
  local a = {}
  for tok in string.gmatch(s or "", "%S+") do a[#a + 1] = tok end
  return a
end

commands.add_command("trial_place", "place entity: <name> <x> <y> [dir]", function(cmd)
  local a = parse_args(cmd.parameter)
  local name, x, y, dir = a[1], tonumber(a[2]), tonumber(a[3]), tonumber(a[4]) or 0
  if not (name and x and y) then emit({ok = false, error = "usage: name x y [dir]"}) return end
  local s = game.surfaces[1]
  local ok_can, can = pcall(function()
    return s.can_place_entity{name = name, position = {x, y}, direction = dir, force = "player"}
  end)
  if not ok_can then emit({ok = false, error = "bad entity name: " .. tostring(can)}) return end
  if not can then emit({ok = false, error = "collision or invalid placement"}) return end
  local ok, res = pcall(function()
    return s.create_entity{name = name, position = {x, y}, direction = dir, force = "player"}
  end)
  if ok and res then
    emit({ok = true, unit_number = res.unit_number})
  else
    emit({ok = false, error = ok and "create_entity returned nil" or tostring(res)})
  end
end)

commands.add_command("trial_remove", "remove player-force entities at x y", function(cmd)
  local a = parse_args(cmd.parameter)
  local x, y = tonumber(a[1]), tonumber(a[2])
  if not (x and y) then emit({ok = false, error = "usage: x y"}) return end
  local s = game.surfaces[1]
  local n = 0
  for _, e in pairs(s.find_entities_filtered{position = {x, y}, force = "player"}) do
    e.destroy(); n = n + 1
  end
  emit({removed = n})
end)

commands.add_command("trial_recipe", "set recipe at x y: <x> <y> <recipe>", function(cmd)
  local a = parse_args(cmd.parameter)
  local x, y, recipe = tonumber(a[1]), tonumber(a[2]), a[3]
  if not (x and y and recipe) then emit({ok = false, error = "usage: x y recipe"}) return end
  local s = game.surfaces[1]
  local ents = s.find_entities_filtered{position = {x, y}, force = "player", type = "assembling-machine"}
  if ents[1] then
    local ok, err = pcall(function() ents[1].set_recipe(recipe) end)
    emit({ok = ok, error = (not ok) and tostring(err) or nil})
  else
    emit({ok = false, error = "no assembler at position"})
  end
end)

commands.add_command("trial_reset", "wipe build area, reset stats, rebuild starter", function(cmd)
  clear_area()
  science_stats().clear()
  build_starter(0)
  emit({ok = true, tick = game.tick, seed = storage.scenario_seed, scenario = storage.scenario_name})
end)

commands.add_command("trial_reset_seed", "wipe build area, reset stats, rebuild seeded starter: <seed>", function(cmd)
  local seed = tonumber(cmd.parameter)
  if seed == nil then emit({ok = false, error = "usage: seed"}) return end
  clear_area()
  science_stats().clear()
  build_starter(seed)
  emit({
    ok = true,
    tick = game.tick,
    seed = storage.scenario_seed,
    layout_id = storage.scenario_layout_id,
    variant = storage.scenario_variant,
    scenario = storage.scenario_name,
    dx = storage.scenario_dx,
    dy = storage.scenario_dy,
    x_idx = storage.scenario_x_idx,
    y_idx = storage.scenario_y_idx,
    source_y = storage.scenario_source_y,
  })
end)

commands.add_command("trial_debug", "diagnose the build-area: power, recipes, statuses", function(cmd)
  local s = game.surfaces[1]
  local area = {{CFG.build_area.x1, CFG.build_area.y1}, {CFG.build_area.x2, CFG.build_area.y2}}
  local out = {assemblers = {}, inserters = {}, chests = {}}
  for _, e in pairs(s.find_entities_filtered{area = area, force = "player"}) do
    if e.type == "assembling-machine" then
      local r = e.get_recipe()
      out.assemblers[#out.assemblers + 1] = {
        name = e.name, x = e.position.x, y = e.position.y,
        recipe = r and r.name or nil,
        status = e.status,
        energy = e.energy,
        crafting_progress = e.crafting_progress,
      }
    elseif e.type == "inserter" then
      out.inserters[#out.inserters + 1] = {
        x = e.position.x, y = e.position.y, dir = e.direction,
        pickup = {x = e.pickup_position.x, y = e.pickup_position.y},
        drop   = {x = e.drop_position.x,   y = e.drop_position.y},
        status = e.status, energy = e.energy,
        held = e.held_stack.valid_for_read and {name=e.held_stack.name, count=e.held_stack.count} or nil,
      }
    elseif e.type == "infinity-container" or e.type == "container" then
      local inv = e.get_inventory(defines.inventory.chest)
      local contents = {}
      if inv then
        for n, c in pairs(inv.get_contents() or {}) do contents[n] = c end
      end
      out.chests[#out.chests + 1] = {
        name = e.name, x = e.position.x, y = e.position.y, contents = contents,
      }
    end
  end
  emit(out)
end)

commands.add_command("trial_state", "list player-force entities in the build area", function(cmd)
  local s = game.surfaces[1]
  local area = {{CFG.build_area.x1, CFG.build_area.y1}, {CFG.build_area.x2, CFG.build_area.y2}}
  local ents = s.find_entities_filtered{area = area, force = "player"}
  local out = {}
  for _, e in pairs(ents) do
    if e.valid then
      local recipe = nil
      if e.type == "assembling-machine" then
        local r = e.get_recipe()
        recipe = r and r.name or nil
      end
      out[#out + 1] = {
        name = e.name, type = e.type,
        x = e.position.x, y = e.position.y,
        dir = e.direction, recipe = recipe,
      }
    end
  end
  emit({
    tick = game.tick,
    count = #out,
    seed = storage.scenario_seed,
    layout_id = storage.scenario_layout_id,
    variant = storage.scenario_variant,
    scenario = storage.scenario_name,
    dx = storage.scenario_dx,
    dy = storage.scenario_dy,
    x_idx = storage.scenario_x_idx,
    y_idx = storage.scenario_y_idx,
    source_y = storage.scenario_source_y,
    entities = out,
  })
end)

commands.add_command("trial_run_ticks", "run for N ticks (paused-aware)", function(cmd)
  local n = tonumber(cmd.parameter) or 0
  storage.target_tick = game.tick + n
  emit({ok = true, target = storage.target_tick})
end)
