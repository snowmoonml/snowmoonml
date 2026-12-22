-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local acoustic_model = require("examples.asr.asr_model")
local speech = require("examples.asr.librispeech_data")
local checkpoint = require("examples.training_checkpoint")
local codec = require("snowmoon.checkpoint.codec")
local tensor = require("snowmoon.core.tensor")

local mode, fixture, output, extra = arg[1], arg[2], arg[3], arg[4]
assert(fixture and output, "expected the frozen fixture and output path")
assert(mode == "reference" or mode == "verify" or mode == "full" or mode == "first" or mode == "resumed",
    "expected reference, verify, full, first, or resumed")
local device = mode == "reference" and "cpu" or (extra or "cpu")
assert(device == "cpu" or device == "cuda", "expected cpu or cuda")

local model = acoustic_model(speech.bands, speech.classes, device)
local parameters = model:parameters()
local optimizer = sm.optim.AdamW(parameters, { lr = 0.001 })
local dataset = speech.open(fixture .. "/batch.cache", device)

local function load_initial()
    checkpoint.load_grouped(fixture .. "/initial.chk", { optimizer }, "frozen-librispeech-conv-ctc-v1", function(step)
        assert(step == 1, "expected initialized AdamW moments")
    end)
end

local function data(value)
    local state = assert(tensor.state(value))
    return state.buffer.data + state.offset
end

local function batch_with_padding()
    local features, targets, lengths = dataset.batches(dataset.count)()
    local time = features:shape()[2]
    local host = features:to("cpu")
    local pointer = data(host)
    local repeated, padded = false, 0
    for row, target in ipairs(targets) do
        for i = 2, #target do repeated = repeated or target[i] == target[i - 1] end
        for frame = lengths[row] + 1, time do
            padded = padded + 1
            for band = 0, speech.bands - 1 do
                pointer[((row - 1) * time + frame - 1) * speech.bands + band] = band % 2 == 0 and 17 or -19
            end
        end
    end
    assert(repeated and padded > 0, "expected repeated labels and mixed-length audio")
    return features, host:to(device), targets, lengths
end

local function compare(name, expected, actual, tolerance)
    local error_size = (actual:to("cpu") - expected):abs():max():get()
    assert(error_size <= tolerance, ("%s max error %.9g exceeds %.9g"):format(name, error_size, tolerance))
    return error_size
end

local function loss_for(logits, targets, lengths)
    return sm.nn.ctc_loss(logits, targets, lengths, speech.blank)
end

local function check_adamw(index, expected, parameter, initial, before)
    local settings, state = initial.settings, initial.states[index]
    local beta1, beta2 = settings.beta1, settings.beta2
    local step = state.step + 1
    local first, second = data(state.first), data(state.second)
    local host_parameter, host_gradient = parameter:to("cpu"), parameter.grad:to("cpu")
    local original, weights, gradients = data(before[index]), data(host_parameter), data(host_gradient)
    local reference_weights, reference_gradients = data(expected.weights[index]), data(expected.weight_gradients[index])
    local maximum, residual, gradient_error, squared_error, squared_reference = 0, 0, 0, 0, 0
    local function update(g, i)
        local m = (beta1 * first[i] + (1 - beta1) * g) / (1 - beta1 ^ step)
        local v = (beta2 * second[i] + (1 - beta2) * g * g) / (1 - beta2 ^ step)
        return settings.lr * (m / (math.sqrt(v) + settings.eps) + settings.weight_decay * original[i])
    end
    for i = 0, parameter:numel() - 1 do
        local a, b = gradients[i], reference_gradients[i]
        local delta, reference_delta = update(a, i), update(b, i)
        local weight_error = math.abs(weights[i] - reference_weights[i])
        local unexplained = math.max(math.abs(weights[i] - original[i] + delta),
            math.abs(reference_weights[i] - original[i] + reference_delta))
        if not (weight_error < math.huge and unexplained <= 2e-6) then
            error(("AdamW parameter %d element %d has unexplained update error %.9g"):format(index, i + 1, unexplained))
        end
        maximum, residual = math.max(maximum, weight_error), math.max(residual, unexplained)
        gradient_error = math.max(gradient_error, math.abs(a - b))
        squared_error, squared_reference = squared_error + (a - b)^2, squared_reference + b^2
    end
    local relative = math.sqrt(squared_reference > 0 and squared_error / squared_reference or squared_error)
    assert(gradient_error <= 2e-4 and relative <= 2e-3,
        ("parameter %d gradient error %.9g, relative L2 %.9g"):format(index, gradient_error, relative))
    return maximum, residual, gradient_error, relative
end

if mode == "reference" or mode == "verify" then
    load_initial()
    local clean, features, targets, lengths = batch_with_padding()
    local batch, time = unpack(features:shape())
    local shape = { batch, math.ceil(time / 2), speech.classes }
    if mode == "reference" then
        ffi.cdef[[
        const char *asr_reference_error(void);
        void *asr_reference_create(const float *const *, const float *const *, const float *const *, int64_t);
        void asr_reference_destroy(void *);
        double asr_reference_training_step(void *, const float *, int64_t, int64_t, const int64_t *,
            const int64_t *, int64_t, const int64_t *, float *, size_t, float *, float *const *, float *const *);
        ]]
        local library = ffi.load(assert(extra, "expected the LibTorch reference library"))
        local count = #parameters
        local weights = ffi.new("const float *[?]", count)
        local first = ffi.new("const float *[?]", count)
        local second = ffi.new("const float *[?]", count)
        local updated = ffi.new("float *[?]", count)
        local gradients = ffi.new("float *[?]", count)
        local initial = optimizer:state_dict().states
        local expected = { logits = tensor.empty(shape, "cpu", "float32"),
            gradient = tensor.empty(shape, "cpu", "float32"), weights = {}, weight_gradients = {} }
        for i, parameter in ipairs(parameters) do
            assert(initial[i].step == 1)
            weights[i - 1], first[i - 1], second[i - 1] = data(parameter), data(initial[i].first), data(initial[i].second)
            expected.weights[i] = tensor.empty(parameter:shape(), "cpu", "float32")
            expected.weight_gradients[i] = tensor.empty(parameter:shape(), "cpu", "float32")
            updated[i - 1], gradients[i - 1] = data(expected.weights[i]), data(expected.weight_gradients[i])
        end
        local reference = assert(library.asr_reference_create(weights, first, second, 1),
            ffi.string(library.asr_reference_error()))
        ffi.gc(reference, library.asr_reference_destroy)
        local labels, counts = {}, {}
        for row, target in ipairs(targets) do
            counts[row] = #target
            for _, token in ipairs(target) do labels[#labels + 1] = token - 1 end
        end
        expected.loss = library.asr_reference_training_step(reference, data(features), batch, time,
            ffi.new("int64_t[?]", batch, lengths), ffi.new("int64_t[?]", #labels, labels), #labels,
            ffi.new("int64_t[?]", batch, counts), data(expected.logits), expected.logits:numel(),
            data(expected.gradient), updated, gradients)
        assert(expected.loss == expected.loss, ffi.string(library.asr_reference_error()))
        checkpoint.with_file(output, "wb", function(file) sm.no_grad(codec.write, file, expected) end)
        print(("LibTorch mixed-length CTC loss %.9g"):format(expected.loss))
    else
        local expected = checkpoint.with_file(output, "rb", codec.read)
        local initial = optimizer:state_dict()
        local before = sm.no_grad(function()
            local values = {}
            for i, parameter in ipairs(parameters) do
                values[i] = parameter:to("cpu")
                local state = initial.states[i]
                state.first, state.second = state.first:to("cpu"), state.second:to("cpu")
            end
            return values
        end)
        local clean_logits, encoded = sm.no_grad(model.forward, model, clean, lengths)
        local logits = model(features:requires_grad_(), lengths)
        local loss = loss_for(logits, targets, encoded)
        local score = loss:get()
        assert(score == sm.no_grad(loss_for, clean_logits, targets, encoded):get(), "input padding changed CTC loss")
        local gradient = sm.grad(function(value) return loss_for(value, targets, encoded) end)(logits):to("cpu")
        loss:backward()
        optimizer:step()
        local input_gradient = features.grad:to("cpu")
        local padding_frames = 0
        for row, length in ipairs(lengths) do
            for frame = length + 1, time do
                for band = 1, speech.bands do assert(input_gradient:get(row, frame, band) == 0) end
            end
            for frame = encoded[row] + 1, shape[2] do
                padding_frames = padding_frames + 1
                for class = 1, speech.classes do assert(gradient:get(row, frame, class) == 0) end
            end
        end
        local loss_error = math.abs(score - expected.loss)
        assert(loss_error <= 2e-5, "LibTorch CTC loss mismatch: " .. loss_error)
        local logits_error = compare("logits", expected.logits, logits, 2e-4)
        local gradient_error = compare("logits gradient", expected.gradient, gradient, 2e-6)
        local weight_error, residual, parameter_gradient, gradient_relative = 0, 0, 0, 0
        for i, parameter in ipairs(parameters) do
            local weight, unexplained, gradient, relative = sm.no_grad(check_adamw, i, expected, parameter, initial, before)
            weight_error, residual = math.max(weight_error, weight), math.max(residual, unexplained)
            parameter_gradient = math.max(parameter_gradient, gradient)
            gradient_relative = math.max(gradient_relative, relative)
        end
        print(("PASS %s mixed-length LibTorch parity | loss error %.8g | logits %.8g | logits gradient %.8g"
            .. " | parameter gradient %.8g (relative L2 %.8g) | weights %.8g | AdamW residual %.8g"
            .. " | %d encoded padding frames with zero gradient")
            :format(device, loss_error, logits_error, gradient_error, parameter_gradient, gradient_relative,
                weight_error, residual, padding_frames))
    end
    dataset.close()
    return
end

local split, total, batch_size, update = 3, 8, 2, 0
local per_epoch = math.ceil(dataset.count / batch_size)
local sampler = {}
function sampler:state_dict()
    return { recipe = "mixed-librispeech-v1", update = update, count = dataset.count, batch_size = batch_size }
end

function sampler:prepare_load_state_dict(state)
    assert(state.recipe == "mixed-librispeech-v1" and state.update == split
        and state.count == dataset.count and state.batch_size == batch_size, "incompatible speech sampler checkpoint")
    return function() update = state.update end
end

local bindings = { sampler = sampler, optimizer = optimizer }
for i, parameter in ipairs(parameters) do bindings["weight." .. i] = parameter end
if mode == "resumed" then
    sm.checkpoint.load(output .. "/first.chk", bindings)
    sm.checkpoint.save(output .. "/loaded.chk", bindings)
else
    load_initial()
end

local batches, active_epoch
local final = mode == "first" and split or total
while update < final do
    local epoch = math.floor(update / per_epoch)
    if epoch ~= active_epoch then
        batches = dataset.batches(batch_size, 10214 + epoch, update % per_epoch)
        active_epoch = epoch
    end
    local features, targets, lengths, records = batches()
    assert(features, "sampler ended before the expected update")
    optimizer:zero_grad()
    local logits, encoded = model(features, lengths)
    local loss = loss_for(logits, targets, encoded)
    local value = loss:get()
    assert(value >= 0 and value < math.huge, "non-finite speech loss")
    loss:backward()
    optimizer:step()
    update = update + 1
    if update > split then
        local ids = {}
        for row, record in ipairs(records) do ids[row] = record.id end
        print(("%d %s %s %a"):format(update, table.concat(ids, ","), table.concat(encoded, ","), value))
    end
end
dataset.close()
sm.checkpoint.save(output .. "/" .. mode .. ".chk", bindings)
