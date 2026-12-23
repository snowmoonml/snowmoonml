-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local checkpoint_file = require("snowmoon.core.checkpoint_file")
local codec = require("snowmoon.checkpoint.codec")
local components_io = require("snowmoon.checkpoint.components")
local lora = require("snowmoon.nn.lora")
local safetensors = require("snowmoon.checkpoint.safetensors")
local sharded = require("snowmoon.checkpoint.sharded")
local tape = require("snowmoon.autograd.tape")

local checkpoint = {}

local function weight_path(path)
    assert(type(path) == "string" and not path:find("\0", 1, true), "expected a weight file path")
    local lower = path:lower()
    if lower:sub(-12) == ".safetensors" then return "single" end
    if lower:sub(-23) == ".safetensors.index.json" then return "sharded" end
end

local function require_model(model)
    assert(type(model) == "table" and type(model.named_parameters) == "function"
        and type(model.load_state_dict) == "function", "expected a model")
end

function checkpoint.save(path, components, options)
    capture.require_eager("saving a checkpoint")
    assert(type(path) == "string", "expected a checkpoint path")
    assert(options == nil or type(options) == "table", "expected checkpoint save options")
    options = options or {}
    for key, value in pairs(options) do
        assert(key == "overwrite" and type(value) == "boolean", "invalid checkpoint option: " .. tostring(key))
    end
    local destination = checkpoint_file.destination(path)
    if not options.overwrite then checkpoint_file.require_new(destination) end
    local contents = components_io.snapshot(components)
    checkpoint_file.atomic_write(destination, function(file) components_io.write(file, contents) end,
        options.overwrite == true, true)
end

function checkpoint.load(path, components)
    capture.require_eager("loading a checkpoint")
    assert(type(path) == "string" and not path:find("\0", 1, true), "expected a checkpoint path")
    local saved = checkpoint_file.with_file(path, "rb", codec.read)
    components_io.restore(components, saved)
end

function checkpoint.load_weights(path, model, options)
    capture.require_eager("loading model weights")
    local portable = weight_path(path)
    require_model(model)
    assert(options == nil or type(options) == "table", "expected weight loading options")
    if portable then
        local tensors = checkpoint.read_tensors(path, options)
        model:load_state_dict(tensors)
        return model
    end
    local name = "model"
    for key, value in pairs(options or {}) do
        assert(key == "component" and type(value) == "string" and value:match("^[%w_][%w_.-]*$"),
            "invalid weight loading option: " .. tostring(key))
        name = value
    end
    local saved = checkpoint_file.with_file(path, "rb", function(file) return codec.read(file, { [name] = true }) end)
    assert(saved[name] ~= nil, "missing checkpoint component " .. name)
    model:load_state_dict(saved[name])
    return model
end

function checkpoint.save_weights(path, model, options)
    capture.require_eager("saving model weights")
    local portable = weight_path(path)
    require_model(model)
    if portable then
        return checkpoint.write_tensors(path, model:state_view(), options)
    end
    return checkpoint.save(path, { model = model }, options)
end

local function tensor_read_options(path, options)
    local format = weight_path(path)
    assert(options == nil or type(options) == "table", "expected Safetensors read options")
    for key, value in pairs(options or {}) do
        assert(key == "float16" and value == "float32", "invalid Safetensors read option: " .. tostring(key))
    end
    return options and options.float16 == "float32", format
end

function checkpoint.read_tensors(path, options)
    capture.require_eager("reading Safetensors")
    local widen_half, format = tensor_read_options(path, options)
    local saved
    if format == "sharded" then
        saved = sharded.read(path, widen_half)
    else
        saved = checkpoint_file.with_file(path, "rb", function(file) return safetensors.read(file, widen_half) end)
    end
    return saved.tensors, saved.metadata
end

function checkpoint.with_tensors(path, operation, options)
    capture.require_eager("reading Safetensors")
    assert(type(operation) == "function", "expected a Safetensors reader callback")
    local widen_half, format = tensor_read_options(path, options)
    if format == "sharded" then return sharded.with_reader(path, widen_half, operation) end
    return checkpoint_file.with_file(path, "rb", function(file)
        return operation(safetensors.reader(file, widen_half))
    end)
end

function checkpoint.write_tensors(path, tensors, options)
    capture.require_eager("writing Safetensors")
    assert(options == nil or type(options) == "table", "expected Safetensors write options")
    options = options or {}
    if weight_path(path) == "sharded" then
        return sharded.write(path, tensors, options)
    end
    for key, value in pairs(options) do
        if key == "max_shard_size" then
            error("Safetensors max_shard_size requires a .safetensors.index.json path", 0)
        end
        assert((key == "overwrite" and type(value) == "boolean") or (key == "metadata" and type(value) == "table"),
            "invalid Safetensors write option: " .. tostring(key))
    end
    local destination = checkpoint_file.destination(path)
    if not options.overwrite then checkpoint_file.require_new(destination) end
    checkpoint_file.atomic_write(destination, function(file)
        tape.no_grad(safetensors.write, file, tensors, options.metadata)
    end, options.overwrite == true, true)
end

function checkpoint.save_adapter(path, model, options)
    capture.require_eager("saving a LoRA adapter")
    assert(weight_path(path) == "single", "LoRA adapter path must end in .safetensors")
    assert(options == nil or type(options) == "table", "expected LoRA adapter save options")
    for key, value in pairs(options or {}) do
        assert(key == "overwrite" and type(value) == "boolean", "invalid LoRA adapter option: " .. tostring(key))
    end
    local values, metadata = lora.snapshot(model)
    return checkpoint.write_tensors(path, values, { overwrite = options and options.overwrite, metadata = metadata })
end

function checkpoint.load_adapter(path, model)
    capture.require_eager("loading a LoRA adapter")
    assert(weight_path(path) == "single", "LoRA adapter path must end in .safetensors")
    local tensors, metadata = checkpoint.read_tensors(path)
    return lora.restore(model, tensors, metadata)
end

return checkpoint
