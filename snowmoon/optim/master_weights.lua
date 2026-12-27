-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local methods = {}
local metatable = { __index = methods, __metatable = "Snowmoon master weights" }
local state_fields = { version = true, dtype = true, values = true }
local entry_fields = { shape = true, value = true }

local function state(value)
    return tensor.state(value)
end

local function assert_sources(self)
    for index, source in ipairs(self._sources) do
        local input, master = state(source), state(self._masters[index])
        assert(input, "MasterWeights source " .. index .. " is not a tensor")
        assert(layout.same_shape(input.shape, master.shape),
            "MasterWeights source " .. index .. " shape changed")
        assert(input.buffer.device == self._source_devices[index] and input.buffer.dtype == self._dtypes[index],
            "MasterWeights source " .. index .. " device or dtype changed")
        assert(master.buffer.device == self._master_devices[index] and master.buffer.dtype == self._master_dtype,
            "MasterWeights master " .. index .. " device or dtype changed")
    end
end

local function copy_source_to_master(source, master, format, master_format)
    tape.no_grad(function()
        local value = source
        if format ~= master_format then value = value:cast(master_format) end
        if value:device() ~= master:device() then value = value:to(master:device()) end
        master:copy_(value)
    end)
end

local function copy_master_to_source(master, source, format, master_format)
    tape.no_grad(function()
        local value = master
        if master_format ~= format then value = value:cast(format) end
        if value:device() ~= source:device() then value = value:to(source:device()) end
        source:copy_(value)
    end)
end

function methods:parameters()
    return layout.copy(self._masters)
end

function methods:load_from_model()
    capture.require_eager("loading MasterWeights from model")
    replay.reject("loading MasterWeights from model")
    assert_sources(self)
    for index, source in ipairs(self._sources) do
        copy_source_to_master(source, self._masters[index], self._dtypes[index], self._master_dtype)
    end
    return self
end

function methods:sync_gradients()
    capture.require_eager("syncing MasterWeights gradients")
    replay.reject("syncing MasterWeights gradients")
    assert_sources(self)
    local gradients = {}
    for index, source in ipairs(self._sources) do
        local gradient = source.grad
        if gradient ~= nil then
            local gradient_state = assert(state(gradient), "MasterWeights source " .. index
                .. " gradient must be a tensor")
            local master = state(self._masters[index])
            assert(dtype.is_floating(gradient_state.buffer.dtype),
                "MasterWeights source " .. index .. " gradient must be floating-point")
            assert(layout.same_shape(gradient_state.shape, master.shape),
                "MasterWeights source " .. index .. " gradient shape mismatch")
            assert(gradient_state.buffer.device == self._source_devices[index],
                "MasterWeights source " .. index .. " gradient device mismatch")
        end
        gradients[index] = gradient
    end
    tape.no_grad(function()
        for index = 1, #self._sources do
            local gradient = gradients[index]
            if gradient == nil then
                rawset(self._masters[index], "grad", nil)
            else
                local value = gradient:detach()
                if value:dtype() ~= self._master_dtype then value = value:cast(self._master_dtype) end
                if value:device() ~= self._masters[index]:device() then value = value:to(self._masters[index]:device()) end
                rawset(self._masters[index], "grad", value:clone())
            end
        end
    end)
    return self
end

function methods:step(optimizer, options)
    capture.require_eager("stepping MasterWeights")
    replay.reject("stepping MasterWeights")
    assert(type(optimizer) == "table" and type(optimizer.step) == "function"
        and type(optimizer.parameters) == "function", "MasterWeights step expects an optimizer")
    if options == nil then options = {} end
    assert(type(options) == "table", "MasterWeights step options must be a table")
    for key in pairs(options) do
        assert(key == "scaler" or key == "copy_to_model",
            "unknown MasterWeights step option: " .. tostring(key))
    end
    local scaler = options.scaler
    if scaler ~= nil then
        assert(type(scaler) == "table" and type(scaler.step) == "function",
            "MasterWeights scaler must be a GradScaler")
    end
    local copy = options.copy_to_model
    if copy == nil then copy = true end
    assert(type(copy) == "boolean", "MasterWeights copy_to_model must be a boolean")
    local parameters = optimizer:parameters()
    assert(type(parameters) == "table" and #parameters == #self._masters,
        "MasterWeights optimizer parameter count mismatch")
    local present = {}
    for index = 1, #parameters do
        local parameter = parameters[index]
        assert(present[parameter] == nil, "MasterWeights optimizer repeats a master parameter")
        present[parameter] = true
    end
    for index = 1, #self._masters do
        assert(present[self._masters[index]], "MasterWeights optimizer parameter " .. index .. " mismatch")
    end
    self:sync_gradients()
    local applied
    if scaler ~= nil then
        applied = scaler:step(optimizer)
    else
        optimizer:step()
        applied = true
    end
    if applied and copy then self:copy_to_model() end
    return applied
end

function methods:copy_to_model()
    capture.require_eager("copying MasterWeights to model")
    replay.reject("copying MasterWeights to model")
    assert_sources(self)
    for index, source in ipairs(self._sources) do
        copy_master_to_source(self._masters[index], source, self._dtypes[index], self._master_dtype)
    end
    return self
end

function methods:state_dict()
    capture.require_eager("reading MasterWeights state")
    replay.reject("reading MasterWeights state")
    assert_sources(self)
    return tape.no_grad(function()
        local values = {}
        for index, master in ipairs(self._masters) do
            values[index] = { shape = layout.copy(state(master).shape), value = master:detach():clone() }
        end
        return { version = 1, dtype = self._master_dtype, values = values }
    end)
end

local function validate_saved(saved, count, shapes, expected_dtype)
    assert(type(saved) == "table" and not getmetatable(saved), "invalid MasterWeights state")
    for key in pairs(saved) do assert(state_fields[key], "unknown MasterWeights state field: " .. tostring(key)) end
    assert(saved.version == 1 and (saved.dtype == "float32" or saved.dtype == "float64"),
        "unsupported MasterWeights state")
    assert(saved.dtype == expected_dtype, "MasterWeights master dtype mismatch")
    local values = saved.values
    assert(type(values) == "table" and getmetatable(values) == nil, "invalid MasterWeights values")
    local entries = 0
    for key in pairs(values) do
        assert(type(key) == "number" and key >= 1 and key <= count and key % 1 == 0,
            "invalid MasterWeights value index")
        entries = entries + 1
    end
    assert(entries == count, "MasterWeights parameter count mismatch")
    local copies = {}
    for index = 1, count do
        local entry = values[index]
        assert(type(entry) == "table" and not getmetatable(entry) and type(entry.shape) == "table"
            and type(entry.value) == "table", "invalid MasterWeights value entry")
        for key in pairs(entry) do
            assert(entry_fields[key], "unknown MasterWeights value field: " .. tostring(key))
        end
        assert(layout.same_shape(entry.shape, shapes[index]), "MasterWeights shape mismatch")
        local value = assert(state(entry.value), "MasterWeights value must be a tensor")
        assert(value.buffer.dtype == saved.dtype and layout.same_shape(value.shape, entry.shape),
            "MasterWeights value dtype or shape mismatch")
        copies[index] = entry.value
    end
    return copies
end

function methods:prepare_load_state_dict(saved)
    capture.require_eager("restoring MasterWeights state")
    replay.reject("restoring MasterWeights state")
    assert_sources(self)
    local shapes = {}
    for index, master in ipairs(self._masters) do shapes[index] = layout.copy(state(master).shape) end
    local copies = validate_saved(saved, #self._masters, shapes, self._master_dtype)
    return function()
        tape.no_grad(function()
            for index, master in ipairs(self._masters) do
                local value = copies[index]
                if value:device() ~= master:device() then value = value:to(master:device()) end
                master:copy_(value)
            end
        end)
    end
end

function methods:load_state_dict(saved)
    self:prepare_load_state_dict(saved)()
    return self
end

local function parameter_list(parameters)
    assert(type(parameters) == "table", "MasterWeights expects a dense parameter array")
    local count, limit = 0, #parameters
    for index in pairs(parameters) do
        assert(type(index) == "number" and index >= 1 and index <= limit and index % 1 == 0,
            "MasterWeights expects a dense parameter array")
        count = count + 1
    end
    assert(count == limit, "MasterWeights expects a dense parameter array")
    assert(count > 0, "MasterWeights requires at least one parameter")
    return count
end

return function(parameters, options)
    capture.require_eager("creating MasterWeights")
    replay.reject("creating MasterWeights")
    if options == nil then options = {} end
    assert(type(options) == "table", "MasterWeights options must be a table")
    for key in pairs(options) do
        assert(key == "dtype" or key == "device", "unknown MasterWeights option: " .. tostring(key))
    end
    local master_dtype = options.dtype == nil and "float32" or options.dtype
    assert(master_dtype == "float32" or master_dtype == "float64",
        "MasterWeights dtype must be float32 or float64")
    local master_device = options.device
    assert(master_device == nil or master_device == "source" or master_device == "cpu" or master_device == "cuda",
        "MasterWeights device must be 'source', 'cpu', or 'cuda'")
    local count = parameter_list(parameters)
    local sources, masters, formats, source_devices, master_devices, seen, storage = {}, {}, {}, {}, {}, {}, {}
    local graph = tape.graph()
    for index = 1, count do
        local source = parameters[index]
        local input = assert(state(source), "MasterWeights parameter " .. index .. " must be a tensor")
        assert(not seen[source] and not storage[input.buffer],
            "MasterWeights parameters must have independent storage")
        assert(not tape.node(graph, source), "MasterWeights parameters must be leaf tensors")
        local format = input.buffer.dtype
        assert(format == "float32" or format == "float64" or dtype.is_narrow_float(format),
            "MasterWeights parameters must be float32, float64, float16, or bfloat16")
        assert(format ~= "float64" or master_dtype == "float64",
            "MasterWeights float64 parameters require float64 masters")
        assert(input.buffer.device == "cpu" or input.buffer.device == "cuda",
            "MasterWeights supports CPU and CUDA parameters")
        seen[source], storage[input.buffer] = true, true
        local target_device
        if master_device == nil or master_device == "source" then
            target_device = input.buffer.device
        else
            target_device = master_device
        end
        local master = tape.no_grad(function()
            local copy = source:detach():cast(master_dtype)
            if copy:device() ~= target_device then copy = copy:to(target_device) end
            copy = copy:clone()
            return copy:requires_grad_()
        end)
        assert(state(master).buffer ~= input.buffer, "MasterWeights master must have independent storage")
        sources[index], masters[index], formats[index] = source, master, format
        source_devices[index], master_devices[index] = input.buffer.device, state(master).buffer.device
    end
    return setmetatable({ _sources = sources, _masters = masters, _dtypes = formats,
        _source_devices = source_devices, _master_devices = master_devices,
        _master_dtype = master_dtype }, metatable)
end
