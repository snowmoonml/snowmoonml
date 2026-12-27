-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local checkpoint = require("examples.training_checkpoint")
local codec = require("snowmoon.checkpoint.codec")

local legacy_header = "SNOWMOON ASR CONV CTC V1"
local legacy_shapes = { "64,25,40", "64", "64,64", "64", "64,64", "64", "29,64", "29" }

local function legacy_weights(path, parameters)
    assert(#parameters == #legacy_shapes, "legacy speech checkpoint shape mismatch")
    return checkpoint.with_file(path, "rb", function(file)
        assert(file:read("*l") == legacy_header, "invalid legacy speech checkpoint")
        local weights = {}
        for index, parameter in ipairs(parameters) do
            local shape = parameter:shape()
            assert(parameter:dtype() == "float32" and table.concat(shape, ",") == legacy_shapes[index]
                and tonumber(file:read("*l")) == parameter:numel(), "legacy speech checkpoint shape mismatch")
            local values = {}
            for i = 1, parameter:numel() do
                local value = tonumber(file:read("*l"))
                assert(value and math.abs(value) <= 3.4028235e38, "invalid legacy speech checkpoint weight")
                values[i] = value
            end
            weights[index] = sm.tensor(values, shape, { device = parameter:device() })
        end
        assert(file:read(1) == nil, "unexpected data in legacy speech checkpoint")
        return weights
    end)
end

local identity_magic = "Snowmoon checkpoint"

local function copy_plain(value, depth, label)
    assert(depth <= 29, label .. " is nested too deeply")
    local kind = type(value)
    if kind == "table" then
        assert(not getmetatable(value), label .. " must contain plain tables")
        local result = {}
        for key, entry in pairs(value) do
            assert(type(key) == "string" or (type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0),
                label .. " keys must be strings or positive integers")
            result[key] = copy_plain(entry, depth + 1, label)
        end
        return result
    end
    assert(kind == "string" or kind == "number" or kind == "boolean", label .. " has unsupported value type " .. kind)
    if kind == "number" then
        assert(value == value and math.abs(value) < math.huge, label .. " numbers must be finite")
    end
    return value
end

local function record(initial, validate)
    local current = initial
    return {
        state_dict = function() return copy_plain(current, 0, "ASR checkpoint metadata") end,
        prepare_load_state_dict = function(_, saved)
            assert(type(saved) == "table" and not getmetatable(saved), "invalid ASR training checkpoint metadata")
            local copy = copy_plain(saved, 0, "ASR checkpoint metadata")
            validate(copy)
            return function() current = copy end
        end,
        get = function() return current end,
    }
end

local function parameter_components(parameters)
    assert(type(parameters) == "table" and #parameters > 0, "expected checkpoint parameters")
    local components = {}
    for index, parameter in ipairs(parameters) do components["parameter_" .. index] = parameter end
    return components
end

local function stub_optimizer()
    return {
        state_dict = function() return {} end,
        prepare_load_state_dict = function(_, saved)
            assert(type(saved) == "table" and not getmetatable(saved), "invalid ASR optimizer state")
            return function() end
        end,
    }
end

local function validate_training(saved)
    assert(saved.version == 1, "unsupported ASR training checkpoint version")
    assert(type(saved.step) == "number" and saved.step >= 0 and saved.step < 2^53
        and saved.step % 1 == 0, "invalid ASR training step")
    assert(type(saved.identity) == "table" and not getmetatable(saved.identity),
        "invalid ASR training identity")
    copy_plain(saved.identity, 0, "ASR training identity")
    local selection = saved.selection
    if selection ~= nil then
        assert(type(selection) == "table" and type(selection.cache) == "string"
            and (selection.metric == "wer" or selection.metric == "cer" or selection.metric == "loss")
            and (selection.decoder == "greedy" or selection.decoder == "beam")
            and type(selection.beam_size) == "number" and selection.beam_size >= 1
            and selection.beam_size < 2^53 and selection.beam_size % 1 == 0
            and type(selection.score) == "number" and selection.score >= 0 and selection.score < math.huge
            and (selection.min_delta == nil or (type(selection.min_delta) == "number"
                and selection.min_delta >= 0 and selection.min_delta < math.huge)),
            "invalid ASR validation selection")
    end
end

local function new_format(path)
    local first = checkpoint.with_file(path, "rb", function(file) return file:read(#identity_magic) end)
    return first == identity_magic
end

local function load_components(path, parameters, optimizer, validate)
    local components = parameter_components(parameters)
    components.optimizer = optimizer or stub_optimizer()
    local training = record({ version = 1, step = 0, identity = {} }, function(saved)
        validate_training(saved)
        if validate ~= nil then validate(saved.identity) end
    end)
    components.training = training
    sm.checkpoint.load(path, components)
    return training.get().step, training.get().identity
end

local asr_checkpoint = {}

function asr_checkpoint.save(path, parameters, optimizer, step)
    return checkpoint.save(path, parameters, optimizer, step)
end

function asr_checkpoint.load(path, parameters, optimizer)
    if not new_format(path) then
        local first = checkpoint.with_file(path, "rb", function(file) return file:read("*l") end)
        if first ~= legacy_header then return checkpoint.load(path, parameters, optimizer) end
        assert(not optimizer, "legacy speech checkpoint has no optimizer state")
        sm.no_grad(function()
            local weights = legacy_weights(path, parameters)
            for index, parameter in ipairs(parameters) do parameter:copy_(weights[index]) end
        end)
        return 0
    end
    local step = load_components(path, parameters, optimizer, nil)
    return step
end

function asr_checkpoint.save_identity(path, parameters, optimizer, step, identity, selection)
    assert(type(path) == "string" and path ~= "", "expected an ASR checkpoint path")
    assert(type(identity) == "table" and not getmetatable(identity), "ASR training identity must be a plain table")
    assert(type(step) == "number" and step >= 0 and step < 2^53 and step % 1 == 0,
        "ASR checkpoint step must be a non-negative exact integer")
    local components = parameter_components(parameters)
    components.optimizer = optimizer or stub_optimizer()
    local state = { version = 1, step = step, identity = copy_plain(identity, 0, "ASR training identity"),
        selection = selection }
    validate_training(state)
    local training = record(state, validate_training)
    components.training = training
    sm.checkpoint.save(path, components, { overwrite = true })
end

function asr_checkpoint.read_training(path)
    local state = checkpoint.with_file(path, "rb", function(file) return codec.read(file, { training = true }).training end)
    assert(type(state) == "table", "checkpoint has no ASR training metadata")
    validate_training(state)
    return state
end

function asr_checkpoint.load_identity(path, parameters, optimizer, validate)
    assert(type(validate) == "function", "ASR load_identity requires a validation callback")
    assert(new_format(path), "legacy ASR checkpoint has no training identity; restart from a versioned checkpoint")
    return load_components(path, parameters, optimizer, validate)
end

return asr_checkpoint
