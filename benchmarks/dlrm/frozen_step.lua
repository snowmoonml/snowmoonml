-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")
local random = require("snowmoon.core.random")
local with_file = require("examples.training_checkpoint").with_file
local replay = require("benchmarks.replay")
local workload = require("benchmarks.dlrm.workload")

local batch_size, updates = workload.batch_size, 2
local fixture_header, reference_header = "SMDLRM1\n", "SMDLRM_REF1\n"
local variable_fixture_header = "SMDLRM2\n"
local float_bytes = ffi.sizeof("float")
assert(ffi.abi("le") and float_bytes == 4, "expected little-endian float32")

local function bytes(file, count)
    local data = assert(file:read(count), "missing DLRM snapshot data")
    assert(#data == count, "truncated DLRM snapshot")
    return data
end

local function read_floats(file, count)
    local value = ffi.new("float[?]", count)
    ffi.copy(value, bytes(file, count * float_bytes), count * float_bytes)
    return value
end

local function host_state(value)
    local host = sm.no_grad(value.to, value, "cpu")
    local state = tensor.state(host)
    assert(host:dtype() == "float32" and state.offset == 0 and layout.is_contiguous(state),
        "expected packed float32 tensor")
    return state
end

local function write_floats(file, values, count)
    assert(file:write(ffi.string(values, count * float_bytes)))
end

local function write_list(file, values)
    write_floats(file, ffi.new("float[?]", #values, values), #values)
end

local function read_list(file, count)
    local data, values = read_floats(file, count), {}
    for i = 1, count do values[i] = data[i - 1] end
    return values
end

local function write_uint32(file, value)
    assert(file:write(ffi.string(ffi.new("uint32_t[1]", value), 4)))
end

local function read_uint32(file, maximum)
    local word = ffi.new("uint32_t[1]")
    ffi.copy(word, bytes(file, 4), 4)
    assert(word[0] >= 1 and word[0] <= maximum, "invalid DLRM fixture count")
    return tonumber(word[0])
end

local function capture(path, stress)
    local draw = random(1729)
    local sizes = stress and { 1, 257, 17 } or { batch_size, batch_size }
    with_file(path, "wb", function(file)
        assert(file:write(stress and variable_fixture_header or fixture_header))
        for _, parameter in ipairs(workload.model("cpu"):parameters()) do
            local state = host_state(parameter)
            write_floats(file, state.buffer.data, state.count)
        end
        if stress then write_uint32(file, #sizes) end
        for _, size in ipairs(sizes) do
            if stress then write_uint32(file, size) end
            local batch = workload.batch(size, draw, stress)
            write_list(file, batch.dense)
            write_list(file, batch.labels)
            for _, ids in ipairs(batch.ids) do write_list(file, ids) end
        end
    end)
    print("Captured batches " .. table.concat(sizes, ", ") .. " with shared float32 weights")
end

local function load_batch(file, batch_size)
    local batch = {
        dense = read_list(file, batch_size * workload.dense_features),
        labels = read_list(file, batch_size), ids = {},
    }
    for field = 1, #workload.table_sizes do batch.ids[field] = read_list(file, batch_size * workload.slots) end
    return batch
end

local parameter_names = { "bottom first weight", "bottom first bias", "bottom second weight", "bottom second bias",
    "top first weight", "top first bias", "top second weight", "top second bias" }
for i = 1, #workload.table_sizes do parameter_names[#parameter_names + 1] = "embedding " .. i end

local function verify(fixture, reference, device)
    local header = bytes(fixture, #fixture_header)
    assert(header == fixture_header or header == variable_fixture_header, "unknown DLRM fixture")
    local variable = header == variable_fixture_header
    assert(bytes(reference, #reference_header) == reference_header, "unknown DLRM reference snapshot")
    local model = workload.model(device)
    local parameters = model:parameters()
    assert(#parameters == #parameter_names, "unexpected DLRM parameters")
    sm.no_grad(function()
        for _, parameter in ipairs(parameters) do
            local values = read_list(fixture, parameter:numel())
            parameter:copy_(sm.tensor(values, parameter:shape(), { device = device }))
        end
    end)
    local optimizer = sm.optim.AdamW(parameters, workload.optimizer)
    local groups = {
        { name = "forward", absolute = 4e-6, relative = 2e-5 },
        { name = "gradients", absolute = 4e-7, relative = 3e-5 },
        { name = "weights", absolute = 4e-7, relative = 2e-6 },
        { name = "first moments", absolute = 4e-8, relative = 3e-5 },
        { name = "second moments", absolute = 2e-9, relative = 6e-5 },
    }

    local function compare(update, group, label, value, propagated_error)
        local state = host_state(value)
        local expected = read_floats(reference, state.count)
        local worst_index, worst_excess = nil, 0
        for i = 0, state.count - 1 do
            local actual = state.buffer.data[i]
            local delta = math.abs(actual - expected[i])
            if not (delta < math.huge) then
                worst_index = i
                break
            end
            local limit = group.absolute + group.relative * math.abs(expected[i])
                + (propagated_error and propagated_error[i] or 0)
            local excess = (delta - limit) / limit
            if excess > worst_excess then worst_index, worst_excess = i, excess end
            if delta > group.max then group.max, group.worst = delta, label end
        end
        if worst_index then
            local reference_value, actual = expected[worst_index], state.buffer.data[worst_index]
            local shape = #state.shape == 0 and "scalar" or table.concat(state.shape, "x")
            error(("update %d | %s | %s (%s) element %d | expected %.9g, got %.9g | absolute error %.3g"
                .. " | atol %.3g, rtol %.3g, propagated gradient error %.3g"):format(update, group.name, label,
                shape, worst_index + 1, reference_value, actual, math.abs(actual - reference_value), group.absolute,
                group.relative, propagated_error and propagated_error[worst_index] or 0), 0)
        end
        return state, expected
    end

    local function unused_rows(update, state, occurrences, label)
        local used = {}
        for _, id in ipairs(occurrences) do used[id] = true end
        for row = 1, state.shape[1] do
            if not used[row] then
                for column = 0, state.shape[2] - 1 do
                    local value = state.buffer.data[(row - 1) * state.shape[2] + column]
                    if value ~= 0 then
                        error(("update %d | gradients | %s unused row %d, column %d | expected 0, got %.9g")
                            :format(update, label, row, column + 1, value), 0)
                    end
                end
            end
        end
    end

    -- A near-zero moment can inherit an earlier gradient error even when the current gradient agrees.
    local moment_errors = {}
    local function accumulate_error(index, gradient, expected, beta1, beta2)
        local budget = moment_errors[index]
        if not budget then
            budget = { ffi.new("double[?]", gradient.count), ffi.new("double[?]", gradient.count) }
            moment_errors[index] = budget
        end
        for j = 0, gradient.count - 1 do
            local a, b = gradient.buffer.data[j], expected[j]
            budget[1][j] = beta1 * budget[1][j] + (1 - beta1) * math.abs(a - b)
            budget[2][j] = beta2 * budget[2][j] + (1 - beta2) * math.abs(a * a - b * b)
        end
        return budget[1], budget[2]
    end

    local count = variable and read_uint32(fixture, 1024) or updates
    for update = 1, count do
        for _, group in ipairs(groups) do group.max, group.worst = 0, "all exact" end
        local size = variable and read_uint32(fixture, 4096) or batch_size
        local raw = load_batch(fixture, size)
        local batch = workload.bind(raw, size, device)
        optimizer:zero_grad()
        local logits = model(batch, function(label, value) compare(update, groups[1], label, value) end)
        local loss = workload.loss(logits, batch.labels)
        compare(update, groups[1], "logits", logits)
        compare(update, groups[1], "loss", loss)
        loss:backward()
        optimizer:step()
        local snapshot = optimizer:state_dict()
        local states = snapshot.states
        for i, parameter in ipairs(parameters) do
            local label = parameter_names[i]
            local gradient, expected = compare(update, groups[2], label, parameter.grad)
            local field = i - (#parameters - #workload.table_sizes)
            if field > 0 then unused_rows(update, gradient, raw.ids[field], label) end
            compare(update, groups[3], label, parameter)
            local state = states[i]
            local step = state and state.step
            if step ~= update then
                error(("update %d | AdamW step | %s | expected %d, got %s")
                    :format(update, label, update, tostring(step)), 0)
            end
            local first_error, second_error
            if variable then
                first_error, second_error = accumulate_error(i, gradient, expected,
                    snapshot.settings.beta1, snapshot.settings.beta2)
            end
            compare(update, groups[4], label, state.first, first_error)
            compare(update, groups[5], label, state.second, second_error)
        end
        print(("%s update %d | batch %d | loss %.8g"):format(device, update, size, loss:get()))
        for _, group in ipairs(groups) do
            print(("%s | max abs %.8g | %s"):format(group.name, group.max, group.worst))
        end
    end
    assert(fixture:read(1) == nil and reference:read(1) == nil, "unexpected trailing DLRM snapshot data")
    print(("PASS %s DLRM parity with LibTorch for %d AdamW updates and unused embedding rows"):format(device, count))
end

if arg[1] == "capture" then
    assert(arg[3] == nil or arg[3] == "stress", "expected capture FIXTURE [stress]")
    capture(assert(arg[2], "expected fixture path"), arg[3] == "stress")
elseif arg[1] == "verify" then
    local device = arg[4] or "cpu"
    assert(device == "cpu" or device == "cuda", "expected cpu or cuda")
    local fixture_path, reference_path = assert(arg[2], "expected fixture path"), assert(arg[3], "expected reference path")
    local ok, problem = pcall(with_file, fixture_path, "rb", function(fixture)
        with_file(reference_path, "rb", function(reference) verify(fixture, reference, device) end)
    end)
    if not ok then replay.fail("DLRM " .. device, problem) end
else
    error("expected capture FIXTURE [stress] or verify FIXTURE REFERENCE [cpu|cuda]")
end
