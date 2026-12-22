-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local build = require("benchmarks.pythia.model")
local files = require("snowmoon.core.checkpoint_file")
local tensor = require("snowmoon.core.tensor")
local layout = require("snowmoon.core.layout")
local payload = require("snowmoon.checkpoint.tensor_bytes")

local checkpoint, fixture, reference, device = arg[1], arg[2], arg[3], arg[4] or "cpu"
assert(checkpoint and fixture and reference and (device == "cpu" or device == "cuda"),
    "usage: verify.lua MODEL.safetensors tokens.txt TRACE.bin [cpu|cuda]")
local batch, context = 2, 8
local ids, labels = {}, {}
files.with_file(fixture, "r", function(file)
    for row = 1, batch do
        local input = assert(file:read("*n"))
        for i = 1, context do
            local target = assert(file:read("*n"))
            ids[#ids + 1], labels[#labels + 1] = input + 1, target + 1
            input = target
        end
    end
    assert(file:read("*n") == nil, "unexpected extra token")
end)
local tokens = sm.indices(ids, { batch, context }, { device = device })
local targets = sm.indices(labels, { batch * context }, { device = device })
local model = build(context, device)
sm.checkpoint.load_weights(checkpoint, model, { float16 = "float32" })
local names, bindings, total = {}, {}, 0
for name, value in model:named_parameters() do
    names[#names + 1], bindings[name], total = name, value, total + value:numel()
end
table.sort(names)
assert(#names == 76 and total == 14067712, "unexpected Pythia parameter count")
local optim_parameters = {}
for i, name in ipairs(names) do optim_parameters[i] = bindings[name] end
local settings = { lr = 2e-4, weight_decay = 0.1, eps = 1e-6 }
local optimizer = sm.optim.AdamW(optim_parameters, settings)
local initial = sm.checkpoint.read_tensors(checkpoint, { float16 = "float32" })

local summaries = {}
-- Limits are maximum absolute error and relative L2 error, respectively.
local limits = {
    embedding = { 0, 0 },
    forward = { 0.02, 3e-4 },
    logits = { 0.02, 3e-4 },
    loss = { 3e-4, 3e-5 },
    grad = { 5e-3, 1e-3 },
    first = { 5e-4, 1e-3 },
    second = { 8e-5, 1e-3 },
    weight = { 4.1e-4, 2e-5 },
    fixed_first = { 5e-7, 3e-7 },
    fixed_second = { 2e-6, 3e-7 },
    fixed_weight = { math.huge, 2e-7 },
}

files.with_file(reference, "rb", function(file)
    local function bytes(count)
        local value = file:read(count)
        assert(value and #value == count, "truncated Pythia reference")
        return value
    end
    local function compare(group, name, value)
        local state = tensor.state(value)
        if state.buffer.device ~= "cpu" or not layout.is_contiguous(state) then
            value = value:to("cpu")
            state = tensor.state(value)
        end
        local source = state.buffer.data + state.offset
        local stat = summaries[group] or { absolute = 0, squared = 0, energy = 0, count = 0, roundoff = 0 }
        summaries[group] = stat
        local fixed_weight = group == "fixed_weight"
        for offset = 0, state.count - 1, 16384 do
            local count = math.min(16384, state.count - offset)
            local chunk = bytes(count * 4)
            local expected = ffi.cast("const float *", chunk)
            for index = 0, count - 1 do
                local actual, target = source[offset + index], expected[index]
                local delta = math.abs(actual - target)
                if not (delta < math.huge) then error("nonfinite value in " .. name) end
                stat.squared = stat.squared + delta * delta
                stat.energy = stat.energy + target * target
                if fixed_weight then
                    -- Fused and separate AdamW arithmetic each round to the parameter's FP32 scale.
                    stat.roundoff = math.max(stat.roundoff, delta / (1e-7 + 2^-22 * math.abs(target)))
                end
                if delta > stat.absolute then
                    stat.absolute, stat.tensor, stat.index = delta, name, offset + index
                end
            end
        end
        stat.count = stat.count + state.count
    end
    local function compare_both(group, name, actual, fixed)
        local position = assert(file:seek())
        compare(group, name, actual)
        assert(file:seek("set", position))
        compare("fixed_" .. group, name, fixed)
    end

    local pass = 0
    local logits = model(tokens, function(stage, value)
        pass = pass + 1
        compare(stage == "embedding" and "embedding" or "forward", ("%d %s"):format(pass, stage), value)
    end)
    compare("logits", "logits", logits)
    local loss = sm.nn.cross_entropy(logits, targets)
    compare("loss", "before update", loss)
    loss:backward()
    optimizer:step()
    local moments = optimizer:state_dict().states
    for i, name in ipairs(names) do
        local value = bindings[name]
        assert(moments[i].step == 1, "incorrect AdamW step")
        local offset = assert(file:seek())
        compare("grad", name, value.grad)
        assert(file:seek("set", offset))
        local gradient = payload.read(bytes, value:shape(), "float32", value:numel() * 4)
        local fixed = initial[name]
        initial[name] = nil
        if device == "cuda" then
            fixed, gradient = fixed:to(device), gradient:to(device)
        end
        fixed:requires_grad_()
        fixed.grad = gradient
        local replay = sm.optim.AdamW({ fixed }, settings)
        replay:step()
        local recorded = replay:state_dict().states[1]
        compare_both("first", name, moments[i].first, recorded.first)
        compare_both("second", name, moments[i].second, recorded.second)
        compare_both("weight", name, value, fixed)
    end
    local after = sm.no_grad(function() return sm.nn.cross_entropy(model(tokens), targets) end)
    compare("loss", "after update", after)
    assert(file:read(1) == nil, "trailing reference data")
    print(("Pythia-14M %s | %d parameters | loss %.9f -> %.9f"):format(device, total, loss:get(), after:get()))
end)

local failures = {}
for _, group in ipairs({ "embedding", "forward", "logits", "loss", "grad", "first", "second", "weight",
    "fixed_first", "fixed_second", "fixed_weight" }) do
    local stat = summaries[group]
    local relative = stat.squared == 0 and 0 or math.sqrt(stat.squared / stat.energy)
    print(("%-12s %9d values | max abs %.6g | relative L2 %.6g")
        :format(group, stat.count, stat.absolute, relative))
    local absolute_limit, relative_limit = unpack(limits[group])
    if stat.absolute > absolute_limit or relative > relative_limit or stat.roundoff > 1 then
        failures[#failures + 1] = ("%s exceeded tolerance at %s[%d]"):format(group, stat.tensor, stat.index)
    end
end
assert(#failures == 0, table.concat(failures, "\n"))
