-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local build = require("benchmarks.smollm2.model")
local tensor = require("snowmoon.core.tensor")
local layout = require("snowmoon.core.layout")
local files = require("snowmoon.core.checkpoint_file")
local payload = require("snowmoon.checkpoint.tensor_bytes")

local path, fixture, reference, device, mode = arg[1], arg[2], arg[3], arg[4] or "cpu", arg[5] or "fp32"
assert(path and fixture and reference and (device == "cpu" or device == "cuda")
    and (mode == "fp32" or mode == "fp32-forward" or mode == "fp64" or mode == "bf16" or mode == "bf16-isolated"
        or mode == "bf16-train"),
    "usage: verify.lua MODEL.safetensors tokens.txt TRACE.bin [cpu|cuda] [fp32|fp32-forward|fp64|bf16|bf16-isolated|bf16-train]")
assert(ffi.abi("le"), "the reference trace requires a little-endian host")
io.stdout:setvbuf("line")
local mixed = mode == "bf16-train"
local train = mode == "fp32" or mixed
local isolate = mode == "bf16-isolated"
local trace_mode = mode == "fp32-forward" and "fp32" or isolate and "bf16" or mode
local use_bf16 = trace_mode == "bf16" or mixed
local batch, time, width, vocabulary = 2, 6, 576, 49152
local positions, labels, seen = {}, {}, {}
local function token(file)
    local value = file:read("*n")
    assert(value and value >= 0 and value < vocabulary and value % 1 == 0, "invalid token in SmolLM2 fixture")
    return value + 1
end
files.with_file(fixture, "r", function(file)
    for _ = 1, batch do
        local input = token(file)
        for _ = 1, time do
            local target = token(file)
            positions[#positions + 1], labels[#labels + 1], seen[input] = input, target, true
            input = target
        end
    end
    assert(file:read("*a"):match("^%s*$"), "unexpected data in SmolLM2 fixture")
end)
local ids = sm.indices(positions, { batch, time }, { device = device })
local targets = sm.indices(labels, nil, { device = device })
local model = build(path, time, device, use_bf16, train)
print(("loaded SmolLM2 checkpoint on %s for %s verification"):format(device, mode))
local shared = model.model.embed_tokens.weight
assert(model.lm_head.weight == shared, "output projection must use the embedding tensor")

local function host(value)
    if value:dtype() ~= "float32" then value = value:cast("float32") end
    if value:device() ~= "cpu" or not layout.is_contiguous(tensor.state(value)) then value = value:to("cpu") end
    return tensor.state(value)
end

local function samples(value)
    local state = host(value)
    local count = math.min(state.count, 257)
    local selected = {}
    for index = 0, count - 1 do
        local offset = count == 1 and 0 or math.floor(index * (state.count - 1) / (count - 1))
        selected[index + 1] = state.buffer.data[state.offset + offset]
    end
    return sm.tensor(selected)
end

local selected, mapping = {}, {}
for id in pairs(seen) do selected[#selected + 1] = id end
table.sort(selected)
assert(not seen[11338], "the probe row must be absent from the input tokens")
selected[#selected + 1] = 11338
for row, id in ipairs(selected) do mapping[id] = row end
local token_rows = {}
for i, id in ipairs(positions) do token_rows[i] = mapping[id] end
local row_ids = sm.indices(selected, { #selected, 1 }, { device = device })
local function rows(value)
    return sm.gather(value, 1, row_ids:expand({ #selected, width }))
end

local function tap(save)
    return sm.custom_gradient(function(value) return value:clone() end, function(_, gradient)
        save(gradient)
        return gradient
    end)
end

local function memory_report(stage)
    if device ~= "cuda" then return end
    local stats = sm.memory.stats()
    print(("CUDA allocator %s | live %d bytes | peak allocated %d bytes | peak reserved %d bytes")
        :format(stage, stats.allocated_bytes, stats.peak_allocated_bytes, stats.peak_reserved_bytes))
end

local groups, order = {}, {}
local function category(name)
    if name:match("^%d+/") or name == "normalized" then return "forward" end
    return name:match("^([^/]+)")
end

files.with_file(reference, "rb", function(file)
    assert(file:read("*l") == "smollm2-135m " .. trace_mode, "wrong SmolLM2 reference mode")
    local function bytes(count)
        local data = file:read(count)
        assert(data and #data == count, "truncated SmolLM2 reference data")
        return data
    end
    local function compare(name, value)
        local label, count = assert(file:read("*l"), "truncated SmolLM2 trace at " .. name):match("^(%S+) (%d+)$")
        assert(label == name and tonumber(count) == value:numel(), "unexpected reference record for " .. name)
        local group = category(name)
        if not groups[group] then
            groups[group] = { absolute = 0, squared = 0, energy = 0, count = 0, worst = 0, scaled_peak = 0 }
            order[#order + 1] = group
        end
        local stat = groups[group]
        local state = host(value)
        local replace = isolate and name:match("^%d+/residual$")
        local position = replace and assert(file:seek())
        local squared, energy, peak, largest = 0, 0, 0, 0
        local predicted, oracle = {}, {}
        for offset = 0, state.count - 1, 16384 do
            local size = math.min(state.count - offset, 16384)
            local chunk = bytes(size * 4)
            local expected = ffi.cast("const float *", chunk)
            local actual = state.buffer.data + state.offset
            for i = 0, size - 1 do
                local target, observed = expected[i], actual[offset + i]
                local delta = math.abs(observed - target)
                assert(delta < math.huge, "nonfinite value in " .. name)
                squared, energy = squared + delta * delta, energy + target * target
                peak, largest = math.max(peak, math.abs(target)), math.max(largest, delta)
                if delta > stat.absolute then
                    stat.absolute, stat.at, stat.expected, stat.actual = delta, name, target, observed
                end
                if name == "logits" then
                    local index = offset + i
                    local row, column = math.floor(index / vocabulary) + 1, index % vocabulary
                    if not predicted[row] or observed > predicted[row].score then predicted[row] = { score = observed, id = column } end
                    if not oracle[row] or target > oracle[row].score then oracle[row] = { score = target, id = column } end
                end
            end
        end
        stat.count = stat.count + value:numel()
        stat.squared, stat.energy = stat.squared + squared, stat.energy + energy
        local relative = squared == 0 and 0 or math.sqrt(squared / energy)
        if relative > stat.worst then stat.worst, stat.worst_at = relative, name end
        stat.scaled_peak = math.max(stat.scaled_peak, largest / math.max(1, peak))
        if name == "logits" then
            local matches = 0
            for row, expected in ipairs(oracle) do
                if predicted[row].id == expected.id then matches = matches + 1 end
            end
            print(("top logits match on %d/%d token positions"):format(matches, #oracle))
        end
        if replace then
            assert(file:seek("set", position))
            return payload.read(bytes, value:shape(), "float32", state.count * 4):to(device):cast("bfloat16")
        end
    end

    local loss
    if train then
        local parameters, names, bindings, total = {}, {}, {}, 0
        for name, value in model:named_parameters() do
            assert(value:dtype() == "float32", "training requires FP32 parameters")
            names[#names + 1], bindings[name], total = name, value, total + value:numel()
        end
        table.sort(names)
        assert(#names == 272 and total == 134515008 and bindings["model.embed_tokens.weight"] == shared,
            "SmolLM2 must register the tied parameter once")
        local before = {}
        for i, name in ipairs(names) do
            parameters[i], before[name] = bindings[name], samples(bindings[name])
            if i % 24 == 0 then collectgarbage("collect") end
        end
        local before_rows = rows(shared)
        local embed_grad, logits_grad
        local observe_embedding = tap(function(gradient) embed_grad = gradient end)
        local observe_logits = tap(function(gradient) logits_grad = gradient end)
        collectgarbage("collect")
        memory_report("before forward")
        local logits, normalized = model(ids, compare, observe_embedding)
        loss = sm.nn.cross_entropy(observe_logits(logits), targets)
        compare("loss.before", loss)
        print(("compared forward records, loss %.9f"):format(loss:get()))
        memory_report("after forward")
        collectgarbage("collect")
        loss:backward()
        print("finished SmolLM2 backward")
        memory_report("after backward")
        sm.no_grad(function()
            local small_ids = sm.indices(token_rows, { #positions, 1 }, { device = device }):expand({ #positions, width })
            local zeros = sm.zeros({ #selected, width }, { device = device })
            local lookup = sm.scatter_add(zeros, 1, small_ids, embed_grad:reshape({ #positions, width }))
            local columns = row_ids:reshape({ 1, #selected }):expand({ #positions, #selected })
            local hidden = mixed and normalized:cast("bfloat16"):cast("float32") or normalized
            local head = sm.gather(logits_grad, 2, columns):transpose(1, 2):matmul(hidden)
            compare("tied.lookup_rows", lookup)
            compare("tied.head_rows", head)
            local decomposition = rows(shared.grad) - (lookup + head)
            local discrepancy = decomposition:abs():max():get()
            local scale = rows(shared.grad):abs():max():get()
            assert(discrepancy <= 3e-7 + 3e-6 * scale,
                "tied gradient does not equal the sum of lookup and projection gradients")
            assert(lookup:abs():max():get() > 0 and head:abs():max():get() > 0, "expected both tied gradient contributions")
            compare("tied.gradient", shared.grad)
            print(("tied gradient decomposition max absolute difference %.6g"):format(discrepancy))
        end)
        local optimizer = sm.optim.AdamW(parameters, { lr = 2e-5, eps = 1e-5, weight_decay = 0.1 })
        assert(#optimizer:parameters() == #names, "AdamW must update the tied parameter once")
        local version = shared:version()
        local before_loss = loss:get()
        logits, normalized, embed_grad, logits_grad, loss = nil, nil, nil, nil, nil
        collectgarbage("collect")
        optimizer:step()
        print("finished SmolLM2 AdamW update")
        memory_report("after AdamW")
        assert(shared:version() == version + 1, "the tied parameter was written more than once")
        sm.no_grad(function()
            for i, name in ipairs(names) do
                local value = bindings[name]
                -- Inspect the live buffers to avoid cloning more than 1 GiB of moments for verification.
                local state = assert(optimizer._state[value], "missing AdamW state for " .. name)
                assert(state.step == 1, "wrong optimizer step count for " .. name)
                assert(value.grad:dtype() == "float32" and state.first:dtype() == "float32" and state.second:dtype() == "float32",
                    "training gradients and AdamW moments must stay FP32")
                compare("gradient/" .. name, samples(value.grad))
                compare("first/" .. name, samples(state.first))
                compare("second/" .. name, samples(state.second))
                compare("update/" .. name, samples(value) - before[name])
                if value == shared then
                    compare("tied.first_rows", rows(state.first))
                    compare("tied.second_rows", rows(state.second))
                    compare("tied.update_rows", rows(shared) - before_rows)
                end
                if i % 24 == 0 then collectgarbage("collect") end
            end
            loss = sm.nn.cross_entropy(model(ids):cast("float32"), targets)
            compare("loss.after", loss)
        end)
        print(("SmolLM2-135M %s %s | %d parameters | loss %.9f -> %.9f")
            :format(device, mode, total, before_loss, loss:get()))
    else
        sm.no_grad(function()
            local logits = model(ids, compare)
            loss = sm.nn.cross_entropy(logits:cast("float32"), targets)
            compare("loss.before", loss)
        end)
        print(("SmolLM2-135M %s against %s | loss %.9f"):format(device, mode, loss:get()))
    end
    if mode ~= "fp32-forward" then assert(file:read(1) == nil, "trailing SmolLM2 reference data") end
end)

-- Absolute and relative L2 gates. Each category also reports its worst record separately.
local forward_limits = use_bf16 and { math.huge, 0.012 } or { 0.12, 8e-4 }
local logits_limits = use_bf16 and { 2, 0.025 } or { 0.025, 4e-4 }
local loss_limits = use_bf16 and { 0.15, 0.025 } or { 8e-4, 1e-4 }
local limits = {
    embedding = { 0, 0 }, forward = forward_limits, logits = logits_limits,
    ["loss.before"] = loss_limits, ["loss.after"] = loss_limits,
    ["tied.lookup_rows"] = { 0.008, 2e-3 }, ["tied.head_rows"] = { 0.003, 2e-3 },
    ["tied.gradient"] = { 0.008, 2e-3 }, gradient = { 0.008, 2e-3 },
    first = { 8e-4, 2e-3 }, second = { 2e-4, 3e-3 }, update = { 5e-6, 8e-3 },
    ["tied.first_rows"] = { 8e-4, 2e-3 }, ["tied.second_rows"] = { 2e-4, 3e-3 },
    ["tied.update_rows"] = { 5e-6, 8e-3 },
}
local failures = {}
for _, name in ipairs(order) do
    local stat = groups[name]
    local relative = stat.squared == 0 and 0 or math.sqrt(stat.squared / stat.energy)
    local limit = assert(limits[name], "missing tolerance for " .. name)
    print(("%-18s %9d values | max abs %.6g | relative L2 %.6g | worst record %.6g (%s)")
        :format(name, stat.count, stat.absolute, relative, stat.worst, stat.worst_at or "exact"))
    if name == "forward" or name == "logits" then
        print(("  max absolute error at %s | reference %.6g vs observed %.6g | worst record scaled peak %.6g")
            :format(stat.at or "exact", stat.expected or 0, stat.actual or 0, stat.scaled_peak))
    end
    if stat.absolute > limit[1] or relative > limit[2] then failures[#failures + 1] = name .. " at " .. stat.at end
    if name == "forward" and use_bf16 and (stat.worst > (isolate and 0.015 or 0.06)
        or stat.scaled_peak > (isolate and 0.025 or 0.075)) then failures[#failures + 1] = "BF16 block error" end
end
assert(#failures == 0, "SmolLM2 parity exceeded tolerance for " .. table.concat(failures, ", "))
