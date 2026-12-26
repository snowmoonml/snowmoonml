-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local tensor = require("snowmoon.core.tensor")
local replay = require("benchmarks.replay")
local training = require("examples.tiny_gpt.shakespeare_char_training")
local data = require("examples.tiny_gpt.shakespeare_data")(assert(arg[1]))

assert(ffi.abi("le") and data.vocabulary == 65, "expected the little-endian Shakespeare fixture")
local fixture = assert(io.open(assert(arg[2]), "rb"))
local snapshot = assert(io.open(assert(arg[3]), "rb"))
local reference_log = assert(arg[4])
local batch, microbatch = 64, 8
local steps = assert(tonumber(arg[5] or "1"), "expected an update count")
assert(steps > 0 and steps % 1 == 0 and (arg[6] == nil or arg[6] == "dropout"), "invalid step replay options")
local config = { layers = 6, heads = 6, width = 384, context = 256, dropout = arg[6] == "dropout" and 0.2 or 0 }
local run = training(data, config, arg[7] or "cuda", batch, microbatch)
local workload = "Shakespeare " .. run.device
local float_bytes = ffi.sizeof("float")
local parameter_bytes = run.parameter_count * float_bytes
local logits_bytes = batch * config.context * data.vocabulary * float_bytes
-- Each parameter is written before the update and again with its gradient and both moments.
local expected_bytes = 5 * parameter_bytes + logits_bytes
local actual_bytes = assert(snapshot:seek("end"))
if actual_bytes ~= expected_bytes then
    replay.fail(workload, ("LibTorch snapshot contains %d bytes, expected %d. Rebuild the reference with current libtorch.cpp.")
        :format(actual_bytes, expected_bytes))
end
assert(snapshot:seek("set", 0))

local function bytes(file, count)
    local contents = assert(file:read(count), "missing snapshot data")
    assert(#contents == count, "truncated snapshot data")
    return contents
end

local function host_state(value)
    local host = value:to("cpu")
    local state = tensor.state(host)
    assert(state.offset == 0 and host:dtype() == "float32", "expected packed float32 tensor")
    return host, state
end

local function host_bytes(value)
    local host, state = host_state(value)
    return ffi.string(state.buffer.data, host:numel() * float_bytes)
end

local function token_bytes(value)
    -- The LibTorch fixture encodes small token IDs as float32.
    return host_bytes(value:to("cpu"):cast("float32"))
end

local function float_values(contents)
    local values = ffi.new("float[?]", #contents / float_bytes)
    ffi.copy(values, contents, #contents)
    return values
end

local names = { "token embedding", "position embedding", "final norm" }
for layer = 1, config.layers do
    for _, part in ipairs({ "attention norm", "qkv", "attention projection", "feed-forward norm", "expand", "contract" }) do
        names[#names + 1] = ("block %d %s"):format(layer, part)
    end
end
assert(#names == #run.parameters, "snapshot parameter list differs from the model")

for i, parameter in ipairs(run.parameters) do
    local contents = bytes(fixture, parameter:numel() * float_bytes)
    if host_bytes(parameter) ~= contents then
        replay.fail(workload, "initial weights differ from the fixture for " .. names[i])
    end
end
-- Skip the single validation batch at the start of the fixture.
local batch_bytes = batch * config.context * float_bytes
assert(fixture:seek("cur", 2 * batch_bytes))

local limits = {
    { name = "pre-update weights", absolute = 2e-6, relative = 2e-5 },
    { name = "logits", absolute = 2e-4, relative = 2e-5 },
    { name = "clipped gradients", absolute = 2e-5, relative = 2e-3 },
    { name = "parameter deltas", absolute = 2e-6, relative = 2e-3 },
    { name = "AdamW first moments", absolute = 2e-6, relative = 2e-3 },
    { name = "AdamW second moments", absolute = 2e-7, relative = 4e-3 },
}

local function compare(metric, label, value, actual_before, expected_before)
    return sm.no_grad(function()
        local host, state = host_state(value)
        local actual, count = state.buffer.data, host:numel()
        local expected = float_values(bytes(snapshot, count * float_bytes))
        local squared, norm, maximum = 0, 0, 0
        local worst, worst_reference, worst_actual = 0, 0, 0
        for i = 0, count - 1 do
            local reference = expected[i] - (expected_before and expected_before[i] or 0)
            local candidate = actual[i] - (actual_before and actual_before[i] or 0)
            local delta = candidate - reference
            local absolute = math.abs(delta)
            if not (absolute < math.huge) then
                replay.fail(workload, ("update %d | %s | %s element %d | expected %.9g, got %.9g | non-finite error")
                    :format(steps, metric.name, label, i + 1, reference, candidate))
            end
            squared, norm = squared + delta * delta, norm + reference * reference
            if absolute > maximum then
                maximum, worst, worst_reference, worst_actual = absolute, i, reference, candidate
            end
        end
        local relative = math.sqrt(norm > 0 and squared / norm or squared)
        if not (maximum <= metric.absolute and relative <= metric.relative) then
            replay.fail(workload, ("update %d | %s | %s element %d | expected %.9g, got %.9g"
                .. " | max abs %.8g (limit %.8g) | relative L2 %.8g (limit %.8g)")
                :format(steps, metric.name, label, worst + 1, worst_reference, worst_actual,
                    maximum, metric.absolute, relative, metric.relative))
        end
        if maximum > (metric.max_abs or -1) then metric.max_abs, metric.abs_label = maximum, label end
        if relative > (metric.max_rel or -1) then metric.max_rel, metric.rel_label = relative, label end
        return expected
    end)
end

local function read_metrics()
    local metrics = {}
    for line in io.lines(reference_log) do
        local step, validation = line:match("^Validation (%d+) | loss (%S+)")
        if step then metrics["validation " .. step] = tonumber(validation) end
        local update, loss, norm, lr = line:match("^Step (%d+)/%d+ | train (%S+) | grad norm (%S+) | lr (%S+)")
        if update then
            metrics["loss " .. update], metrics["norm " .. update], metrics["lr " .. update] =
                tonumber(loss), tonumber(norm), tonumber(lr)
        end
    end
    return metrics
end

local reference = read_metrics()
local function close(label, actual, tolerance)
    local expected = assert(reference[label], "missing LibTorch " .. label)
    local difference = math.abs(expected - actual)
    if not (difference <= tolerance) then
        replay.fail(workload, ("%s | expected %.9g, got %.9g | absolute error %.8g (limit %.8g)")
            :format(label, expected, actual, difference, tolerance))
    end
    print(("%s | Snowmoon %.9g | LibTorch %.9g | abs %.8g"):format(label, actual, expected, difference))
end

local function update(step)
    local inputs, labels = bytes(fixture, batch_bytes), bytes(fixture, batch_bytes)
    local offset = 1
    local loss, norm, lr = run:update(function(x, y)
        local count = microbatch * config.context * float_bytes
        if token_bytes(x) ~= inputs:sub(offset, offset + count - 1)
            or token_bytes(y) ~= labels:sub(offset, offset + count - 1) then
            replay.fail(workload, ("update %d | microbatch %d differs from the training fixture")
                :format(step, (offset - 1) / count + 1))
        end
        offset = offset + count
    end)
    assert(offset == batch_bytes + 1, "incomplete fixed update")
    close("loss " .. step, loss, 2e-4)
    close("norm " .. step, norm, 2e-4)
    close("lr " .. step, lr, 1e-8)
end

close("validation 0", run:validation(1), 2e-4)
for step = 1, steps - 1 do update(step) end
local before, reference_before = {}, {}
for i, parameter in ipairs(run.parameters) do
    before[i] = float_values(host_bytes(parameter))
    reference_before[i] = compare(limits[1], names[i], parameter)
end
local forward, forwards = run.model.forward, 0
run.model.forward = function(self, ...)
    local logits = forward(self, ...)
    forwards = forwards + 1
    compare(limits[2], "microbatch " .. forwards, logits)
    return logits
end
update(steps)
run.model.forward = forward
assert(forwards == batch / microbatch, "incomplete logits snapshot")
assert(fixture:read(1) == nil and fixture:close(), "unexpected data after fixed batches")

local moments = {}
for _, optimizer in ipairs(run.optimizers) do
    local states = optimizer:state_dict().states
    for i, parameter in ipairs(optimizer:parameters()) do moments[parameter] = states[i] end
end
for i, parameter in ipairs(run.parameters) do
    local state = moments[parameter]
    local step = state and state.step
    if step ~= steps then
        replay.fail(workload, ("update %d | AdamW step | %s | expected %d, got %s")
            :format(steps, names[i], steps, tostring(step)))
    end
    compare(limits[3], names[i], parameter.grad)
    compare(limits[4], names[i], parameter, before[i], reference_before[i])
    compare(limits[5], names[i], state.first)
    compare(limits[6], names[i], state.second)
end
assert(snapshot:read(1) == nil and snapshot:close(), "unexpected data after the optimizer snapshot")
close("validation " .. steps, run:validation(1), 2e-4)
for _, metric in ipairs(limits) do
    print(("%s | max abs %.8g (%s) | relative L2 %.8g (%s)")
        :format(metric.name, metric.max_abs, metric.abs_label, metric.max_rel, metric.rel_label))
end
print(("PASS matched six-layer FP32 update %d on %s | dropout %.1f | %d tokens per update | %d parameter tensors")
    :format(steps, run.device, config.dropout, batch * config.context, #run.parameters))
