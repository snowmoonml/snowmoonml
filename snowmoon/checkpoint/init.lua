-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local checkpoint_file = require("snowmoon.core.checkpoint_file")
local device_module = require("snowmoon.core.device")
local dtype_module = require("snowmoon.core.dtype")
local codec = require("snowmoon.checkpoint.codec")
local components_io = require("snowmoon.checkpoint.components")
local lora = require("snowmoon.nn.lora")
local safetensors = require("snowmoon.checkpoint.safetensors")
local sharded = require("snowmoon.checkpoint.sharded")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local checkpoint = {}
local json = require("snowmoon.core.json")
local replay = require("snowmoon.core.replay")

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

local function tensor_read_options(path, options, allow_device, allow_mmap)
    local format = weight_path(path)
    assert(options == nil or type(options) == "table", "expected Safetensors read options")
    local widen_half, target, target_dtype, mmap = false, "cpu", nil, false
    for key, value in pairs(options or {}) do
        if key == "mmap" and allow_mmap then
            assert(type(value) == "boolean", "invalid Safetensors read option: mmap")
            mmap = value
        elseif key == "float16" then
            assert(value == "float32", "invalid Safetensors read option: " .. tostring(key))
            widen_half = true
        elseif key == "device" and allow_device then
            assert(type(value) == "string" and value ~= "", "invalid Safetensors read option: device")
            local ok, normalized = pcall(device_module.normalize, value)
            assert(ok, "invalid Safetensors read option: device")
            target = normalized
        elseif key == "dtype" and allow_device then
            assert(type(value) == "string" and value ~= "", "invalid Safetensors read option: dtype")
            local ok, resolved = pcall(dtype_module.resolve, value)
            assert(ok and dtype_module.is_floating(resolved.name), "invalid Safetensors read option: dtype")
            target_dtype = resolved.name
        else
            error("invalid Safetensors read option: " .. tostring(key), 0)
        end
    end
    return widen_half, target, format, target_dtype, mmap
end

function checkpoint.read_tensors(path, options)
    capture.require_eager("reading Safetensors")
    local widen_half, target, format, target_dtype, mmap = tensor_read_options(path, options, true, true)
    local saved
    if mmap and format == "sharded" then
        saved = sharded.read_mmap(path, widen_half)
    elseif mmap then
        saved = safetensors.mmap(path, widen_half)
    elseif format == "sharded" then
        saved = sharded.read(path, widen_half)
    else
        saved = checkpoint_file.with_file(path, "rb", function(file) return safetensors.read(file, widen_half) end)
    end
    for name, value in pairs(saved.tensors) do
        local current = value
        if target_dtype and dtype_module.is_floating(current:dtype()) and current:dtype() ~= target_dtype then
            current = current:cast(target_dtype)
        end
        if target ~= "cpu" then current = current:to(target) end
        saved.tensors[name] = current
    end
    return saved.tensors, saved.metadata
end

local function with_file_tensors(path, operation, widen_half, mmap)
    if mmap then
        local read, names, metadata, close = safetensors.mmap_reader(path, widen_half)
        local ok, result = pcall(operation, read, names, metadata)
        close()
        if not ok then error(result, 0) end
        return result
    end
    return checkpoint_file.with_file(path, "rb", function(file)
        local read, names, metadata = safetensors.reader(file, widen_half)
        return operation(read, names, metadata)
    end)
end

function checkpoint.with_tensors(path, operation, options)
    capture.require_eager("reading Safetensors")
    assert(type(operation) == "function", "expected a Safetensors reader callback")
    local widen_half, _, format, _, mmap = tensor_read_options(path, options, false, true)
    if format == "sharded" then
        if mmap then return sharded.with_reader_mmap(path, widen_half, operation) end
        return sharded.with_reader(path, widen_half, operation)
    end
    return with_file_tensors(path, operation, widen_half, mmap)
end

local function named_tensor_options(path, name, options)
    assert(type(name) == "string" and name ~= "", "tensor name must be a nonempty string")
    assert(options == nil or type(options) == "table", "expected Safetensors tensor read options")
    local path_options, tensor_options = {}, {}
    for key, value in pairs(options or {}) do
        if key == "float16" or key == "mmap" then
            path_options[key] = value
        elseif key == "shape" or key == "source_dtype" or key == "dtype" or key == "device" then
            tensor_options[key] = value
        else
            error("invalid Safetensors read_tensor option: " .. tostring(key), 0)
        end
    end
    local widen_half, _, format, _, mmap = tensor_read_options(path, path_options, false, true)
    return tensor_options, widen_half, format, mmap
end

function checkpoint.read_tensor(path, name, options)
    capture.require_eager("reading Safetensors tensor")
    local tensor_options, widen_half, format, mmap = named_tensor_options(path, name, options)
    if format == "sharded" then return sharded.read_tensor(path, name, widen_half, mmap, tensor_options) end
    return with_file_tensors(path, function(read)
        return read(name, tensor_options)
    end, widen_half, mmap)
end

function checkpoint.tensor_shape(path, name, options)
    return checkpoint.tensor_info(path, name, options).shape
end

function checkpoint.tensor_info(path, name, options)
    capture.require_eager("reading Safetensors tensor metadata")
    local tensor_options, widen_half, format = named_tensor_options(path, name, options)
    if format == "sharded" then return sharded.tensor_info(path, name, widen_half, tensor_options) end
    return checkpoint_file.with_file(path, "rb", function(file)
        local _, _, _, inspect = safetensors.reader(file, widen_half)
        return inspect(name, tensor_options)
    end)
end

function checkpoint.write_tensor(path, name, value, options)
    capture.require_eager("writing a Safetensors tensor")
    assert(type(name) == "string" and name ~= "" and name ~= "__metadata__",
        "tensor name must be a nonempty non-reserved string")
    assert(tensor.state(value) ~= nil, "write_tensor value must be a tensor")
    return checkpoint.write_tensors(path, { [name] = value }, options)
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

function checkpoint.load_config(path, options)
    return checkpoint.read_config(path, options)
end

function checkpoint.read_config(path, options)
    capture.require_eager("reading JSON configuration")
    replay.reject("reading JSON configuration")
    assert(type(path) == "string" and not path:find("\0", 1, true), "expected a JSON config path")
    assert(options == nil or type(options) == "table", "expected JSON config read options")
    for key in pairs(options or {}) do
        assert(key == "max_depth", "invalid JSON config read option: " .. tostring(key))
    end
    local content = checkpoint_file.with_file(path, "rb", function(file)
        local value = file:read("*a")
        assert(value ~= nil, "cannot read JSON configuration")
        return value
    end)
    return json.decode(content, options)
end

function checkpoint.save_config(path, config, options)
    return checkpoint.write_config(path, config, options)
end

function checkpoint.write_config(path, config, options)
    capture.require_eager("writing JSON configuration")
    replay.reject("writing JSON configuration")
    assert(type(path) == "string" and not path:find("\0", 1, true), "expected a JSON config path")
    assert(options == nil or type(options) == "table", "expected JSON config write options")
    options = options or {}
    for key, value in pairs(options) do
        assert(key == "overwrite" and type(value) == "boolean",
            "invalid JSON config write option: " .. tostring(key))
    end
    local content = json.encode(config) .. "\n"
    local destination = checkpoint_file.destination(path)
    if not options.overwrite then checkpoint_file.require_new(destination) end
    checkpoint_file.atomic_write(destination, function(file)
        assert(file:write(content))
    end, options.overwrite == true, true)
    return destination
end

function checkpoint.tensor_names(path, options)
    capture.require_eager("reading Safetensors")
    return checkpoint.with_tensors(path, function(_, names)
        local result = {}
        for index, name in ipairs(names) do result[index] = name end
        return result
    end, options)
end

function checkpoint.metadata(path, options)
    capture.require_eager("reading Safetensors metadata")
    return checkpoint.with_tensors(path, function(_, _, metadata)
        local result = {}
        for key, value in pairs(metadata or {}) do
            assert(type(key) == "string" and (type(value) == "string"
                or (type(value) == "number" and value == value and value >= 0 and value < 2^53
                    and value % 1 == 0)), "Safetensors metadata entries must be strings or non-negative integers")
            result[key] = value
        end
        return result
    end, options)
end

function checkpoint.has_tensor(path, name, options)
    capture.require_eager("reading Safetensors")
    assert(type(name) == "string" and name ~= "", "tensor name must be a nonempty string")
    local found = false
    checkpoint.with_tensors(path, function(_, names)
        for _, entry in ipairs(names) do
            if entry == name then found = true break end
        end
    end, options)
    return found
end

function checkpoint.tensor_count(path, options)
    return #checkpoint.tensor_names(path, options)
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
