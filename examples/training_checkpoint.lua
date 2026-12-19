local ffi = require("ffi")
local sm = require("snowmoon")
local tensor_state = require("snowmoon.core.tensor")

local checkpoint_file = require("snowmoon.core.checkpoint_file")
local checkpoint_codec = require("snowmoon.checkpoint.codec")
local checkpoint_components = require("snowmoon.checkpoint.components")

local checkpoint = {}
local header = "SNOWMOON TRAINING CHECKPOINT V1"
local grouped_header = "SNOWMOON GROUPED TRAINING CHECKPOINT V1"
local validation_header = "SNOWMOON GROUPED TRAINING CHECKPOINT V2"
local versioned_header = "SNOWMOON GROUPED TRAINING CHECKPOINT V3"
local named_header = "SNOWMOON GROUPED TRAINING CHECKPOINT WITH NAMED STATE V1"
local settings_header = "SNOWMOON CHECKPOINT WITH SETTINGS V4"
local max_settings_bytes = 65536

local function line(file)
    local value = assert(file:read("*l"), "truncated checkpoint")
    return value
end

local function integer(value, label)
    assert(value and value >= 0 and value < 2^53 and value % 1 == 0, "invalid checkpoint " .. label)
    return value
end

local function finite(value)
    return value and value == value and math.abs(value) < math.huge
end

local function signature(tensor)
    return tensor:dtype() .. " " .. table.concat(tensor:shape(), ",")
end

local function write_tensor(file, tensor)
    assert(file:write(signature(tensor), "\n"))
    local flat = tensor:to("cpu"):reshape({ tensor:numel() })
    for i = 1, flat:numel() do
        local value = flat:get(i)
        assert(finite(value), "checkpoint contains a non-finite tensor value")
        assert(file:write(("%.9g\n"):format(value)))
    end
end

local function read_tensor(file, target, device)
    assert(line(file) == signature(target), "checkpoint shape mismatch or wrong dtype")
    local values = {}
    for i = 1, target:numel() do
        local value = tonumber(line(file))
        assert(finite(value) and finite(tonumber(ffi.cast("float", value))), "invalid checkpoint tensor value")
        values[i] = value
    end
    return sm.tensor(values, target:shape(), { device = device, dtype = target:dtype() })
end

local function write_optimizer(file, data, write)
    assert(data.groups == nil, "legacy checkpoint format cannot save optimizer parameter groups; use sm.checkpoint.save")
    local tag = write and data.kind .. "/1" or data.kind
    write = write or write_tensor
    assert(file:write(tag, "\n", #data.states, "\n"))
    local keys = {}
    for name in pairs(data.settings) do keys[#keys + 1] = name end
    table.sort(keys)
    assert(file:write(#keys, "\n"))
    for _, key in ipairs(keys) do assert(file:write(("%s %.17g\n"):format(key, data.settings[key]))) end
    for _, state in ipairs(data.states) do
        assert(file:write(state and state.step or 0, "\n"))
        if state then
            write(file, state.first)
            write(file, state.second)
        end
    end
end

local function read_optimizer(file, kind, parameters, optimizer, read, versioned)
    read = read or read_tensor
    local name, version = kind:match("^(%w+)/(%d+)$")
    if name then
        assert(version == "1", "unsupported checkpoint optimizer format: " .. kind)
        kind = name
    else
        assert(not versioned, "missing checkpoint optimizer format: " .. kind)
    end
    assert(kind == "SGD" or kind == "AdamW", "invalid checkpoint optimizer kind")
    local count = integer(tonumber(line(file)), "optimizer parameter count")
    assert(count == #parameters, "optimizer parameter count mismatch")
    local data = { kind = kind, settings = {}, states = {} }
    for _ = 1, integer(tonumber(line(file)), "settings count") do
        local key, raw = line(file):match("^(%w[%w_]*) (%S+)$")
        local value = tonumber(raw)
        assert(key and finite(value) and data.settings[key] == nil, "invalid checkpoint optimizer setting")
        data.settings[key] = value
    end
    for index = 1, count do
        local step = integer(tonumber(line(file)), "optimizer update count")
        if step == 0 then
            data.states[index] = false
        else
            assert(kind == "AdamW", "unexpected moments for stateless optimizer")
            local parameter = parameters[index]
            local device = optimizer and parameter:device() or "cpu"
            data.states[index] = { step = step, first = read(file, parameter, device, index, "first moment"),
                second = read(file, parameter, device, index, "second moment") }
        end
    end
    return data
end

local function check_parameters(optimizer, parameters)
    if not optimizer then return end
    local actual = optimizer:parameters()
    assert(#actual == #parameters, "optimizer parameter count mismatch")
    for index, parameter in ipairs(actual) do
        assert(parameter == parameters[index], "optimizer checkpoint parameter order mismatch")
    end
end

checkpoint.with_file = checkpoint_file.with_file
checkpoint.absolute = checkpoint_file.absolute
checkpoint.destination = checkpoint_file.destination
checkpoint.require_new = checkpoint_file.require_new
checkpoint.atomic_write = checkpoint_file.atomic_write

function checkpoint.save(path, parameters, optimizer, step)
    check_parameters(optimizer, parameters)
    step = integer(step or 0, "step")
    checkpoint.atomic_write(path, function(file)
        assert(file:write(header, "\n", step, "\n", #parameters, "\n"))
        sm.no_grad(function()
            for _, parameter in ipairs(parameters) do write_tensor(file, parameter) end
            if optimizer then
                write_optimizer(file, optimizer:state_dict())
            else
                assert(file:write("weights\n"))
            end
        end)
    end)
end

function checkpoint.load(path, parameters, optimizer)
    check_parameters(optimizer, parameters)
    for _, parameter in ipairs(parameters) do
        tensor_state.assert_writable(assert(tensor_state.state(parameter), "checkpoint destination must be a tensor"))
    end
    return sm.no_grad(function()
        local pack = checkpoint.with_file(path, "rb", function(file)
            assert(line(file) == header, "invalid training checkpoint")
            local step = integer(tonumber(line(file)), "step")
            assert(tonumber(line(file)) == #parameters, "checkpoint parameter count mismatch")
            local weights = {}
            for index, parameter in ipairs(parameters) do weights[index] = read_tensor(file, parameter, parameter:device()) end
            local kind = line(file)
            local state = kind ~= "weights" and read_optimizer(file, kind, parameters, optimizer) or nil
            assert(file:read(1) == nil, "unexpected data in checkpoint")
            return { step = step, weights = weights, state = state }
        end)
        if optimizer then optimizer:load_state_dict(assert(pack.state, "checkpoint has no optimizer state")) end
        for index, parameter in ipairs(parameters) do parameter:copy_(pack.weights[index]) end
        return pack.step
    end)
end

local function check_binary_values(state)
    for i = 0, state.count - 1 do
        assert(finite(state.buffer.data[i]), "checkpoint contains a non-finite tensor value")
    end
end

local function write_binary_tensor(file, value)
    local host = tensor_state.state(value:to("cpu"))
    assert(file:write(signature(value), "\n"))
    if host.count > 0 then
        check_binary_values(host)
        assert(file:write(ffi.string(host.buffer.data, host.count * 4)))
    end
    assert(file:write("\n"))
end

local function read_binary_tensor(file, value, target, label, mismatches)
    local actual, expected = line(file), signature(value)
    if actual ~= expected then
        -- Each grouped tensor stores one four-byte float per element. Use the
        -- saved shape to skip this payload and inspect the rest of the group.
        local dtype, shape = actual:match("^(%w+) ([%d,]*)$")
        assert(dtype == "float32" or dtype == "bfloat16", "invalid checkpoint tensor signature for " .. label)
        local count, extents = 1, {}
        for extent in shape:gmatch("%d+") do
            extents[#extents + 1] = extent
            count = integer(count * integer(tonumber(extent), "extent"), "tensor size")
        end
        assert(shape == table.concat(extents, ","), "invalid checkpoint shape for " .. label)
        mismatches[#mismatches + 1] = ("%s: expected %s, found %s"):format(label, expected, actual)
        assert(file:seek("cur", integer(count * 4, "tensor byte count")))
        assert(file:read(1) == "\n", "invalid checkpoint tensor terminator for " .. label)
        return nil
    end
    local tensor = tensor_state.empty(value:shape(), "cpu", "float32")
    local state = tensor_state.state(tensor)
    if state.count > 0 then
        local size = state.count * 4
        local bytes = file:read(size)
        assert(bytes and #bytes == size, "truncated checkpoint tensor")
        ffi.copy(state.buffer.data, bytes, size)
        check_binary_values(state)
    end
    assert(file:read(1) == "\n", "invalid checkpoint tensor terminator")
    return target == "cpu" and tensor or tensor:to(target)
end

local function grouped_parameters(optimizers)
    local groups, seen = {}, {}
    for index, optimizer in ipairs(optimizers) do
        groups[index] = optimizer:parameters()
        for _, parameter in ipairs(groups[index]) do
            assert(parameter:dtype() == "float32" and not seen[parameter], "invalid checkpoint parameter group")
            tensor_state.assert_writable(tensor_state.state(parameter))
            seen[parameter] = true
        end
    end
    return groups
end

local function check_validation(loss, batches)
    assert(finite(loss) and loss >= 0, "invalid checkpoint validation loss")
    assert(integer(batches, "validation batch count") > 0, "invalid checkpoint validation batch count")
end

local function read_envelope(file)
    local kind = line(file)
    if kind ~= settings_header then return kind end
    local size = integer(tonumber(line(file)), "settings size")
    assert(size > 0 and size <= max_settings_bytes, "invalid embedded settings size")
    local source = file:read(size)
    assert(source and #source == size, "truncated embedded settings")
    return line(file), source
end

local function check_grouped_format(kind)
    assert(kind == grouped_header or kind == validation_header or kind == versioned_header or kind == named_header,
        "unsupported grouped checkpoint format: " .. kind)
end

function checkpoint.embedded_settings(path)
    return checkpoint.with_file(path, "rb", function(file)
        local kind, source = read_envelope(file)
        check_grouped_format(kind)
        return source
    end)
end

local function read_grouped_header(file, recipe, expected_settings)
    local kind, source = read_envelope(file)
    if expected_settings then assert(source == expected_settings, "checkpoint settings changed while opening the resume file") end
    check_grouped_format(kind)
    assert(line(file) == recipe, "checkpoint recipe mismatch")
    local step, position, rng
    if kind ~= named_header then
        step = integer(tonumber(line(file)), "step")
        position = integer(tonumber(line(file)), "position")
        rng = integer(tonumber(line(file)), "RNG state")
    end
    local validation
    if kind ~= grouped_header then
        local record = line(file)
        if kind == validation_header or record ~= "-" then
            local loss, batches = record:match("^(%S+) (%d+)$")
            loss, batches = tonumber(loss), tonumber(batches)
            check_validation(loss, batches)
            validation = { loss = loss, batches = batches }
        end
    end
    return step, position, rng, validation, kind
end

function checkpoint.best_validation(path, recipe, batches)
    local file, problem, code = io.open(path, "rb")
    if not file then
        assert(code == 2, problem)
        return nil
    end
    return checkpoint_file.with_open_file(file, function(input)
        local _, _, _, validation = read_grouped_header(input, recipe)
        assert(validation and validation.batches == batches, "best checkpoint validation setup mismatch")
        return validation.loss
    end)
end

local function named_components(optimizers, groups, progress)
    local components = { progress = progress }
    for index, parameters in ipairs(groups) do
        local optimizer = optimizers[index]
        components["optimizer." .. index] = {
            state_dict = function() return optimizer:state_dict() end,
            prepare_load_state_dict = function(_, state)
                local commit = optimizer:prepare_load_state_dict(state)
                for _, entry in ipairs(state.states) do
                    assert((entry and entry.step or 0) == progress.step, "optimizer and training steps differ")
                end
                return commit
            end,
        }
        for slot, parameter in ipairs(parameters) do
            components[("group.%d.parameter.%d.weight"):format(index, slot)] = parameter
        end
    end
    return components
end

local progress_methods = {}
function progress_methods:state_dict()
    return { step = self.step, position = self.position, dropout_rng = self.dropout_rng }
end

function progress_methods:prepare_load_state_dict(state)
    local step = integer(state.step, "step")
    local position = integer(state.position, "position")
    local rng = integer(state.dropout_rng, "RNG state")
    self.validate(step, position, rng)
    return function() self.step, self.position, self.dropout_rng = step, position, rng end
end

local function save_grouped(path, optimizers, recipe, step, position, rng, validation, replace, settings_source, named)
    assert(ffi.abi("le") and type(recipe) == "string" and not recipe:find("[\r\n]"), "invalid checkpoint recipe")
    if validation then check_validation(validation.loss, validation.batches) end
    local groups = grouped_parameters(optimizers)
    checkpoint.atomic_write(path, function(file)
        if settings_source then
            assert(#settings_source > 0 and #settings_source <= max_settings_bytes, "invalid embedded settings size")
            assert(file:write(settings_header, "\n", #settings_source, "\n", settings_source))
        end
        assert(file:write(named and named_header or versioned_header, "\n", recipe, "\n"))
        step, position, rng = integer(step, "step"), integer(position, "position"), integer(rng, "RNG state")
        if not named then assert(file:write(step, "\n", position, "\n", rng, "\n")) end
        assert(file:write(validation and ("%.17g %d\n"):format(validation.loss, validation.batches) or "-\n"))
        if named then
            local progress = setmetatable({ step = step, position = position, dropout_rng = rng },
                { __index = progress_methods })
            local snapshot = checkpoint_components.snapshot(named_components(optimizers, groups, progress))
            return checkpoint_components.write(file, snapshot)
        end
        assert(file:write(#groups, "\n"))
        sm.no_grad(function()
            for index, parameters in ipairs(groups) do
                assert(file:write(#parameters, "\n"))
                for _, parameter in ipairs(parameters) do write_binary_tensor(file, parameter) end
                write_optimizer(file, optimizers[index]:state_dict(), write_binary_tensor)
            end
        end)
    end, replace, settings_source ~= nil)
end

function checkpoint.save_grouped(path, optimizers, recipe, step, position, rng, validation, replace, settings_source)
    return save_grouped(path, optimizers, recipe, step, position, rng, validation, replace, settings_source, false)
end

function checkpoint.save_named(path, optimizers, recipe, step, position, rng, validation, replace, settings_source)
    return save_grouped(path, optimizers, recipe, step, position, rng, validation, replace, settings_source, true)
end

function checkpoint.load_grouped(path, optimizers, recipe, validate, expected_settings)
    assert(ffi.abi("le"), "grouped checkpoints require a little-endian host")
    local groups = grouped_parameters(optimizers)
    return sm.no_grad(function()
        local pack = checkpoint.with_file(path, "rb", function(file)
            local step, position, rng, _, kind = read_grouped_header(file, recipe, expected_settings)
            if kind == named_header then
                return { named = checkpoint_codec.read(file) }
            end
            validate(step, position, rng)
            assert(tonumber(line(file)) == #groups, "checkpoint group count mismatch")
            local weights, states, mismatches = {}, {}, {}
            for index, parameters in ipairs(groups) do
                assert(tonumber(line(file)) == #parameters, "checkpoint parameter count mismatch")
                local function read(input, parameter, device, slot, field)
                    local label = ("group %d parameter %d %s"):format(index, slot, field)
                    return read_binary_tensor(input, parameter, device, label, mismatches)
                end
                for slot, parameter in ipairs(parameters) do
                    weights[parameter] = read(file, parameter, parameter:device(), slot, "weight")
                end
                local state = read_optimizer(file, line(file), parameters, optimizers[index], read, kind == versioned_header)
                local expected = optimizers[index]:state_dict()
                assert(state.kind == expected.kind, "optimizer kind mismatch")
                for name, value in pairs(expected.settings) do
                    assert(state.settings[name] == value, "optimizer setting mismatch: " .. name)
                end
                for name in pairs(state.settings) do
                    assert(expected.settings[name] ~= nil, "unknown optimizer setting: " .. name)
                end
                for _, entry in ipairs(state.states) do
                    assert((entry and entry.step or 0) == step, "optimizer and training steps differ")
                end
                states[index] = state
            end
            assert(file:read(1) == nil, "unexpected data in checkpoint")
            assert(#mismatches == 0, "checkpoint shape or dtype mismatch:\n  " .. table.concat(mismatches, "\n  "))
            return { step, position, rng, weights = weights, states = states }
        end)
        if pack.named ~= nil then
            assert(type(pack.named) == "table" and type(pack.named.progress) == "table", "missing checkpoint progress")
            local progress = setmetatable({ step = pack.named.progress.step, validate = validate },
                { __index = progress_methods })
            checkpoint_components.restore(named_components(optimizers, groups, progress), pack.named)
            return progress.step, progress.position, progress.dropout_rng
        end
        for index, optimizer in ipairs(optimizers) do optimizer:load_state_dict(pack.states[index]) end
        for _, parameters in ipairs(groups) do
            for _, parameter in ipairs(parameters) do parameter:copy_(pack.weights[parameter]) end
        end
        return unpack(pack, 1, 3)
    end)
end

return checkpoint
