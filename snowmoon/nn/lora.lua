-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local binding = require("snowmoon.nn.parameter_binding")
local capture = require("snowmoon.core.capture")
local Dropout = require("snowmoon.nn.dropout")
local init = require("snowmoon.nn.init")
local layout = require("snowmoon.core.layout")
local linear = require("snowmoon.nn.linear")
local Module = require("snowmoon.nn.module")
local plan = require("snowmoon.ops.dropout_plan")
local prng = require("snowmoon.core.prng")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local lora = {}
local fields = { targets = true, rank = true, alpha = true, dropout = true, seed = true, generator = true,
    dtype = true }

local function adapter_forward(self, input)
    if self.dropout then input = self.dropout(input) end
    local a, b = self.a, self.b
    if a:dtype() == "bfloat16" then a = a:cast("float32") end
    if b:dtype() == "bfloat16" then b = b:cast("float32") end
    return input:matmul(a:transpose(1, 2)):matmul(b:transpose(1, 2)) * self.scale
end

local function adapted_forward(self, input)
    if self.lora and self.lora.merged then return linear.forward(self, input) end
    if tensor.state(input) and input:dtype() == "bfloat16" then
        local wide = input:cast("float32")
        return (linear.forward(self, wide) + self.lora(wide)):cast("bfloat16")
    end
    return linear.forward(self, input) + self.lora(input)
end

local function module_list(model)
    assert(type(model) == "table" and type(model.named_modules) == "function", "expected a LoRA model")
    local modules, names = {}, {}
    for name, layer in model:named_modules() do
        modules[name] = layer
        names[#names + 1] = name
    end
    table.sort(names)
    return modules, names
end

local function config(options)
    binding.options(options, fields, "LoRA")
    local rank = options.rank
    assert(type(rank) == "number" and rank > 0 and rank < 2^53 and rank % 1 == 0,
        "LoRA rank must be a positive integer")
    local alpha = options.alpha == nil and rank or options.alpha
    assert(type(alpha) == "number" and alpha > 0 and alpha < math.huge, "LoRA alpha must be positive and finite")
    local dropout = options.dropout == nil and 0 or options.dropout
    plan.validate_probability(dropout)
    if options.seed ~= nil then prng.key(options.seed) end
    local generator = options.generator
    assert(generator == nil or (dropout > 0 and prng.is_generator(generator)),
        "LoRA generator requires dropout and a random generator")
    local format = options.dtype or "float32"
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "LoRA dtype must be float32 or bfloat16 or float64")
    return { rank = rank, alpha = alpha, dropout = dropout, seed = options.seed, generator = generator,
        dtype = format }
end

local function targets(modules, names, selected)
    local result, seen = {}, {}
    if selected == "all-linear" then
        for _, name in ipairs(names) do
            if modules[name].forward == linear.forward then result[#result + 1] = name end
        end
    else
        if selected == nil and modules[""].forward == linear.forward then selected = { "" } end
        assert(selected ~= nil, 'LoRA requires target paths or targets = "all-linear"')
        layout.dense_length(selected, "LoRA targets", function(value) return type(value) == "string" end)
        for _, name in ipairs(selected) do
            assert(type(name) == "string" and modules[name], "unknown LoRA target: " .. tostring(name))
            assert(modules[name].forward == linear.forward, "LoRA target must be a Linear: " .. name)
            assert(not seen[name], "duplicate LoRA target: " .. name)
            seen[name] = true
            result[#result + 1] = name
        end
        table.sort(result)
    end
    assert(#result > 0, "no Linear layers matched LoRA targets")
    return result
end

local function adapter(layer, settings, generator, a, b)
    local result = Module(adapter_forward):register_parameter("a", a):register_parameter("b", b)
    result.rank, result.alpha, result.probability = settings.rank, settings.alpha, settings.dropout
    result.scale = settings.alpha / settings.rank
    result.merged = false
    if generator then result:register_module("dropout", Dropout(settings.dropout, { generator = generator })) end
    return result:train(layer:training_mode() ~= false)
end

local function prefix(name) return name == "" and "lora." or name .. ".lora." end

local function existing(modules, names)
    local result = {}
    for _, name in ipairs(names) do
        if modules[name].forward == adapted_forward then result[#result + 1] = name end
    end
    return result
end

local function checked_adapters(model, expect_merged)
    local modules, names = module_list(model)
    local selected = existing(modules, names)
    assert(#selected > 0, "model has no LoRA adapters")
    local entries, seen_weights = {}, {}
    for _, name in ipairs(selected) do
        local layer = modules[name]
        local adapter = layer.lora
        assert(not seen_weights[layer.weight],
            "LoRA merge does not support shared target weights: " .. name)
        seen_weights[layer.weight] = true
        if expect_merged then
            assert(adapter.merged == true, "LoRA adapter is not merged: " .. name)
        else
            assert(adapter.merged ~= true, "LoRA adapter is already merged: " .. name)
        end
        local weight_state = assert(tensor.state(layer.weight),
            "LoRA target weight must be a tensor: " .. name)
        assert(#weight_state.shape == 2, "LoRA target weight must be a matrix: " .. name)
        local a_state = assert(tensor.state(adapter.a), "LoRA adapter factor a must be a tensor: " .. name)
        local b_state = assert(tensor.state(adapter.b), "LoRA adapter factor b must be a tensor: " .. name)
        local out_features, in_features = weight_state.shape[1], weight_state.shape[2]
        assert(#a_state.shape == 2 and a_state.shape[1] == adapter.rank and a_state.shape[2] == in_features,
            "LoRA adapter factor a shape mismatch: " .. name)
        assert(#b_state.shape == 2 and b_state.shape[1] == out_features and b_state.shape[2] == adapter.rank,
            "LoRA adapter factor b shape mismatch: " .. name)
        local format = weight_state.buffer.dtype
        assert(format == "float32" or format == "float64" or format == "bfloat16",
            "LoRA target weight must be float32, float64, or bfloat16: " .. name)
        assert(a_state.buffer.device == weight_state.buffer.device
            and b_state.buffer.device == weight_state.buffer.device,
            "LoRA adapter factors must share the target device: " .. name)
        entries[#entries + 1] = { name = name, layer = layer, adapter = adapter, format = format }
    end
    return entries
end

local function adapter_delta(entry)
    local adapter, format = entry.adapter, entry.format
    local calculation = format == "float64" and "float64" or "float32"
    local a = adapter.a:dtype() == calculation and adapter.a or adapter.a:cast(calculation)
    local b = adapter.b:dtype() == calculation and adapter.b or adapter.b:cast(calculation)
    local delta = tape.no_grad(function()
        local product = b:matmul(a) * (adapter.alpha / adapter.rank)
        if product:dtype() ~= format then product = product:cast(format) end
        return product:detach()
    end)
    return delta
end

local function apply(model, modules, names, settings, saved)
    local parameters = model:parameters()
    for _, value in ipairs(parameters) do
        assert(not tape.node(tape.graph(), value), "LoRA requires leaf base parameters")
    end
    local generator, key = settings.generator, nil
    if not saved or (settings.dropout > 0 and not generator) then
        local seed = settings.seed or math.random(0, 2^53 - 1)
        if not saved then key = prng.key(seed) end
        if settings.dropout > 0 and not generator then generator = prng.generator(seed) end
    end
    local prepared, seen = {}, {}
    for index, name in ipairs(names) do
        local layer = modules[name]
        assert(layer.lora == nil, "Linear member lora is already in use: " .. name)
        local o, i = unpack(layer.weight:shape())
        local a_shape, b_shape = { settings.rank, i }, { o, settings.rank }
        local device = layer.weight:device()
        local a, b
        if saved then
            local key_prefix = prefix(name)
            a = binding.tensor(saved[key_prefix .. "a"], a_shape, "cpu", settings.dtype, key_prefix .. "a")
            b = binding.tensor(saved[key_prefix .. "b"], b_shape, "cpu", settings.dtype, key_prefix .. "b")
            if device ~= "cpu" then a, b = a:to(device), b:to(device) end
            seen[key_prefix .. "a"], seen[key_prefix .. "b"] = true, true
            a, b = a:requires_grad_(), b:requires_grad_()
        elseif settings.dtype == "bfloat16" then
            local raw = init.kaiming_uniform(a_shape, { source = prng.fold_in(key, index),
                gain = 1 / math.sqrt(3), device = device })
            a = raw:detach():cast("bfloat16"):requires_grad_()
            b = tensor.full(b_shape, 0, { device = device, dtype = "bfloat16" }):requires_grad_()
        else
            a = init.kaiming_uniform(a_shape, { source = prng.fold_in(key, index), gain = 1 / math.sqrt(3),
                device = device, dtype = settings.dtype })
            b = tensor.full(b_shape, 0, { device = device, dtype = settings.dtype })
            a, b = a:requires_grad_(), b:requires_grad_()
        end
        prepared[index] = adapter(layer, settings, generator, a, b)
    end
    for name in pairs(saved or {}) do assert(seen[name], "unexpected LoRA tensor: " .. name) end

    for _, value in ipairs(parameters) do value:requires_grad_(false):zero_grad() end
    for index, name in ipairs(names) do
        local layer = modules[name]
        layer:register_module("lora", prepared[index])
        layer.forward = adapted_forward
    end
    return model
end

function lora.attach(model, options)
    capture.require_eager("attaching LoRA adapters")
    replay.reject("attaching LoRA adapters")
    local settings = config(options)
    local modules, names = module_list(model)
    assert(#existing(modules, names) == 0, "model already has LoRA adapters")
    return apply(model, modules, targets(modules, names, options.targets), settings)
end

function lora.parameters(model)
    local modules, names = module_list(model)
    local result = {}
    for _, name in ipairs(existing(modules, names)) do
        local adapter = modules[name].lora
        result[#result + 1] = adapter.a
        result[#result + 1] = adapter.b
    end
    return result
end

local function adjusted_weight(weight, delta, subtract)
    if weight:dtype() == "bfloat16" then
        local left, right = weight:cast("float32"), delta:cast("float32")
        local result = subtract and (left - right) or (left + right)
        return result:cast("bfloat16")
    end
    return subtract and (weight - delta) or (weight + delta)
end

function lora.merge(model)
    capture.require_eager("merging LoRA adapters")
    replay.reject("merging LoRA adapters")
    local entries = checked_adapters(model, false)
    local planned = {}
    for index, entry in ipairs(entries) do
        local delta = adapter_delta(entry)
        planned[index] = { name = entry.name, layer = entry.layer, adapter = entry.adapter,
            weight = entry.layer.weight, delta = delta }
    end
    tape.no_grad(function()
        for _, item in ipairs(planned) do
            item.weight:copy_(adjusted_weight(item.weight, item.delta, false))
        end
    end)
    for _, item in ipairs(planned) do
        item.adapter.merged = true
        item.adapter.merged_delta = item.delta
    end
    return model
end

function lora.unmerge(model)
    capture.require_eager("unmerging LoRA adapters")
    replay.reject("unmerging LoRA adapters")
    local entries = checked_adapters(model, true)
    local planned = {}
    for index, entry in ipairs(entries) do
        local delta = entry.adapter.merged_delta
        assert(tensor.state(delta) ~= nil, "missing merged LoRA delta: " .. entry.name)
        planned[index] = { name = entry.name, layer = entry.layer, adapter = entry.adapter,
            weight = entry.layer.weight, delta = delta }
    end
    tape.no_grad(function()
        for _, item in ipairs(planned) do
            item.weight:copy_(adjusted_weight(item.weight, item.delta, true))
        end
    end)
    for _, item in ipairs(planned) do
        item.adapter.merged = false
        item.adapter.merged_delta = nil
    end
    return model
end

function lora.snapshot(model)
    local modules, names = module_list(model)
    local selected = existing(modules, names)
    assert(#selected > 0, "model has no LoRA adapters")
    local settings, values = modules[selected[1]].lora, {}
    for _, name in ipairs(selected) do
        local adapter = modules[name].lora
        assert(adapter.rank == settings.rank and adapter.alpha == settings.alpha
            and adapter.probability == settings.probability, "LoRA adapters have different settings")
        local key_prefix = prefix(name)
        values[key_prefix .. "a"], values[key_prefix .. "b"] = adapter.a, adapter.b
    end
    return values, {
        snowmoon_adapter = "lora-v1",
        rank = ("%.0f"):format(settings.rank),
        alpha = ("%.17g"):format(settings.alpha),
        dropout = ("%.17g"):format(settings.probability),
        dtype = settings.dtype,
    }
end

function lora.restore(model, saved, metadata)
    capture.require_eager("restoring LoRA adapters")
    replay.reject("restoring LoRA adapters")
    assert(metadata.snowmoon_adapter == "lora-v1", "unsupported Snowmoon LoRA adapter format")
    local saved_dtype = metadata.dtype
    if saved_dtype == nil then
        for _, value in pairs(saved) do
            local state = tensor.state(value)
            if state then saved_dtype = state.buffer.dtype break end
        end
    end
    local settings = config({ rank = tonumber(metadata.rank), alpha = assert(tonumber(metadata.alpha), "missing LoRA alpha"),
        dropout = assert(tonumber(metadata.dropout), "missing LoRA dropout"), dtype = saved_dtype or "float32" })
    local modules, names = module_list(model)
    local current = existing(modules, names)
    for _, name in ipairs(current) do
        assert(modules[name].lora.merged ~= true,
            "cannot restore LoRA adapters while merged; call unmerge first")
    end
    local selected = {}
    for key in pairs(saved) do
        local target = key:match("^(.*)%.lora%.a$")
        if key == "lora.a" then target = "" end
        if target then selected[#selected + 1] = target end
    end
    assert(#selected > 0, "LoRA checkpoint has no targets")
    table.sort(selected)
    if #current == 0 then return apply(model, modules, targets(modules, names, selected), settings, saved) end

    assert(#current == #selected, "LoRA checkpoint targets differ from the attached adapters")
    local commits, count = {}, 0
    for index, name in ipairs(current) do
        assert(name == selected[index], "LoRA checkpoint targets differ from the attached adapters")
        local target = modules[name].lora
        assert(target.rank == settings.rank and target.alpha == settings.alpha
            and target.probability == settings.dropout, "LoRA checkpoint settings differ at " .. name)
        local key_prefix = prefix(name)
        commits[index] = target:prepare_load_state_dict({ a = saved[key_prefix .. "a"], b = saved[key_prefix .. "b"] })
    end
    for _ in pairs(saved) do count = count + 1 end
    assert(count == 2 * #current, "unexpected LoRA tensors in checkpoint")
    for _, commit in ipairs(commits) do commit() end
    return model
end

return lora
