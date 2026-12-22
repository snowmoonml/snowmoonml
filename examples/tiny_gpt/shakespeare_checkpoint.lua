-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local codec = require("snowmoon.checkpoint.codec")
local components = require("snowmoon.checkpoint.components")
local files = require("snowmoon.core.checkpoint_file")
local random = require("snowmoon.core.random")

local checkpoint = {}

local function read(path, selected)
    return files.with_file(path, "rb", function(file) return codec.read(file, selected) end)
end

local function read_training(path)
    local training = read(path, { training = true }).training
    assert(type(training) == "table", "checkpoint has no Shakespeare training state")
    return training
end

local function record(state)
    return {
        state_dict = function() return state end,
        prepare_load_state_dict = function() return function() end end,
    }
end

local function bindings(run, state)
    local result = { model = run.model, training = record(state) }
    for index, optimizer in ipairs(run.optimizers) do result["optimizer." .. index] = optimizer end
    return result
end

local function check_validation(validation)
    assert(type(validation) == "table" and type(validation.loss) == "number"
        and validation.loss >= 0 and validation.loss < math.huge, "invalid checkpoint validation loss")
    local batches = validation.batches
    assert(type(batches) == "number" and batches > 0 and batches < 2^53 and batches % 1 == 0,
        "invalid checkpoint validation batch count")
end

function checkpoint.settings(path)
    return read_training(path).settings
end

function checkpoint.best_validation(path, recipe, batches)
    local file, problem, code = io.open(path, "rb")
    if not file then
        assert(code == 2, problem)
        return nil
    end
    local state = files.with_open_file(file, function(input) return codec.read(input, { training = true }).training end)
    assert(type(state) == "table" and state.recipe == recipe, "checkpoint recipe mismatch")
    check_validation(state.validation)
    assert(state.validation.batches == batches, "best checkpoint validation setup mismatch")
    return state.validation.loss
end

function checkpoint.save(path, run, validation, replace, settings)
    if validation then check_validation(validation) end
    local state = { recipe = run.recipe, vocabulary = run.data.characters, step = run.step, position = run.position,
        dropout_rng = run.dropout_state(), validation = validation, settings = settings }
    sm.checkpoint.save(path, bindings(run, state), { overwrite = replace == true })
end

function checkpoint.load(path, run, updates, expected_settings)
    local saved = read(path)
    local state = saved.training
    assert(type(state) == "table", "checkpoint has no Shakespeare training state")
    assert(state.settings == expected_settings, "checkpoint settings changed while opening the resume file")
    assert(state.recipe == run.recipe and state.vocabulary == run.data.characters, "checkpoint recipe mismatch")
    assert(type(state.step) == "number" and state.step >= 0 and state.step % 1 == 0 and state.step <= updates,
        "invalid checkpoint update or checkpoint is beyond the requested step count")
    assert(state.position == state.step * run.accumulation, "checkpoint data position mismatch")
    if state.validation then check_validation(state.validation) end
    local draw, rng_state = random(state.dropout_rng)
    for index in ipairs(run.optimizers) do
        local name = "optimizer." .. index
        local optimizer = saved[name]
        assert(type(optimizer) == "table" and type(optimizer.states) == "table", "missing checkpoint state for " .. name)
        for parameter, entry in pairs(optimizer.states) do
            local step = type(entry) == "table" and entry.step or (entry == false and 0)
            assert(step == state.step, name .. " and training steps differ for " .. tostring(parameter))
        end
    end
    components.restore(bindings(run, state), saved)
    return state.step, state.position, draw, rng_state
end

function checkpoint.init_from(path, run)
    local lower = path:lower()
    if lower:match("%.safetensors$") or lower:match("%.safetensors%.index%.json$") then
        return sm.checkpoint.load_weights(path, run.model)
    end
    local saved = read(path, { model = true, training = true })
    if saved.training ~= nil then
        assert(type(saved.training) == "table" and saved.training.vocabulary == run.data.characters,
            "checkpoint character vocabulary mismatch")
    end
    assert(saved.model ~= nil, "missing checkpoint component model")
    run.model:load_state_dict(saved.model)
end

return checkpoint
