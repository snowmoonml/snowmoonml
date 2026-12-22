-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local speech = require("examples.asr.librispeech_data")
local acoustic_model = require("examples.asr.asr_model")
local checkpoint = require("examples.training_checkpoint")
local speech_checkpoint = require("examples.asr.asr_checkpoint")
local ctc_reference = require("benchmarks.asr.ctc_reference")
local encoder_reference = require("benchmarks.asr.encoder_reference")
local reference = require("tests.reference")

local recipe = "frozen-librispeech-conv-ctc-v1"
local batch_size, seed = 4, 10214
local parameter_names = { "stem weight", "stem bias", "first weight", "first bias", "second weight",
    "second bias", "classifier weight", "classifier bias" }

local function training(device, observe)
    local model = acoustic_model(speech.bands, speech.classes, device, observe)
    local parameters = model:parameters()
    return model, parameters, sm.optim.AdamW(parameters, { lr = 0.001 })
end

local function step(model, optimizer, audio, targets, lengths)
    optimizer:zero_grad()
    local logits, output_lengths = model(audio, lengths)
    local loss = sm.nn.ctc_loss(logits, targets, output_lengths, speech.blank)
    loss:backward()
    optimizer:step()
    return loss:get(), logits, output_lengths
end

local function cache_batch(source, destination, records)
    checkpoint.with_file(source, "rb", function(input)
        checkpoint.with_file(destination, "wb", function(output)
            assert(output:write(assert(input:read("*l")), "\n"))
            for _, record in ipairs(records) do
                assert(input:seek("set", record.offset))
                local bytes = assert(input:read(record.bytes))
                assert(#bytes == record.bytes, "source feature cache changed during capture")
                assert(output:write(("%s\t%d\t%s\n"):format(record.id, record.frames, record.text), bytes))
            end
        end)
    end)
end

local function capture(source, directory, weights, size)
    assert(size > 0 and size % 1 == 0, "expected a positive batch size")
    local dataset = speech.open(source, "cpu")
    local model, parameters, optimizer = training("cpu")
    if weights and weights ~= "" then speech_checkpoint.load(weights, parameters) end
    -- The legacy checkpoint holds model weights. Prime the moments on the
    -- first batch, then freeze the second batch for both measured updates.
    local next_batch = dataset.batches(size, seed)
    step(model, optimizer, next_batch())
    local _, _, _, records = next_batch()
    dataset.close()
    assert(records and #records == size, "expected two full batches in the feature cache")
    cache_batch(source, directory .. "/batch.cache", records)
    checkpoint.save_grouped(directory .. "/initial.chk", { optimizer }, recipe, 1, 1, seed)
    print(("Captured %d LibriSpeech utterances and a 1-step AdamW state"):format(size))
end

local function errors(expected, actual)
    local delta = actual - expected
    local norm = (expected * expected):sum():get()
    local square = (delta * delta):sum():get()
    local max = delta:abs():max():get()
    return max, math.sqrt(norm > 0 and square / norm or square)
end

local function compare(name, expected, actual, absolute, relative)
    local max, ratio = errors(expected, actual)
    print(("%s | max abs %.8g | relative L2 %.8g"):format(name, max, ratio))
    assert(max <= absolute and ratio <= relative, name .. " exceeded tolerance")
end

local function verify_encoder(features, lengths, parameters, observed, encoded)
    local weights = {}
    for i, parameter in ipairs(parameters) do weights[i] = reference.values(parameter) end
    local expected, expected_lengths = encoder_reference(reference.values(features), features:shape(), lengths, weights)
    assert(#expected_lengths == #encoded and table.concat(expected_lengths, ",") == table.concat(encoded, ","),
        "encoder lengths differ from reference")
    assert(#observed == #expected, "missing encoder stages")
    for i, stage in ipairs(expected) do
        assert(table.concat(observed[i]:shape(), ",") == table.concat(stage.shape, ","), stage.name .. " shape mismatch")
        local actual = reference.values(observed[i])
        local max, squared, norm, worst = 0, 0, 0, 1
        for j, value in ipairs(stage.values) do
            local delta = math.abs(actual[j] - value)
            assert(delta < math.huge, stage.name .. " has non-finite error at element " .. j)
            if delta > max then max, worst = delta, j end
            squared, norm = squared + delta * delta, norm + value * value
        end
        local relative = math.sqrt(norm > 0 and squared / norm or squared)
        print(("Encoder %s vs Lua reference | max abs %.8g at element %d | relative L2 %.8g")
            :format(stage.name, max, worst, relative))
        assert(max <= 3e-4 and relative <= 1e-5, stage.name .. " exceeded float32 tolerance")
    end
end

local function ctc(logits, targets, lengths, device)
    local leaf = logits:to(device):requires_grad_()
    local loss = sm.nn.ctc_loss(leaf, targets, lengths, speech.blank)
    loss:backward()
    return loss:get(), leaf.grad:to("cpu")
end

local function load_initial(directory, optimizer)
    checkpoint.load_grouped(directory .. "/initial.chk", { optimizer }, recipe, function(updates, batch, rng)
        assert(updates == 1 and batch == 1 and rng == seed)
    end)
end

local function verify_splits(directory, device)
    local dataset = speech.open(directory .. "/batch.cache", "cpu")
    local features, targets, lengths = dataset.batches(batch_size)()
    dataset.close()
    assert(dataset.count == batch_size and lengths[1] < lengths[batch_size], "expected a padded batch of four")

    local noisy = features:to("cpu")
    for row, length in ipairs(lengths) do
        for frame = length + 1, lengths[batch_size] do
            for band = 1, speech.bands do noisy:set_(12, row, frame, band) end
        end
    end

    local function run(source, sizes)
        local model, parameters, optimizer = training(device)
        load_initial(directory, optimizer)
        local input = source:to(device):requires_grad_()
        local before = sm.no_grad(function()
            local copy = {}
            for i, parameter in ipairs(parameters) do copy[i] = parameter:to("cpu") end
            return copy
        end)
        local first, total = 1, 0
        for _, size in ipairs(sizes) do
            local last = first + size - 1
            local group_lengths, group_targets = {}, {}
            for row = first, last do
                group_lengths[#group_lengths + 1], group_targets[#group_targets + 1] = lengths[row], targets[row]
            end
            local group = input:slice(1, first, last):slice(2, 1, lengths[last])
            local logits, encoded = model(group, group_lengths)
            local loss = sm.nn.ctc_loss(logits, group_targets, encoded, speech.blank) * (size / batch_size)
            total = total + loss:get()
            loss:backward()
            first = last + 1
        end
        assert(first == batch_size + 1)
        optimizer:step()
        return sm.no_grad(function()
            local deltas, gradients = {}, {}
            for i, parameter in ipairs(parameters) do
                deltas[i] = parameter:to("cpu") - before[i]
                gradients[i] = parameter.grad:to("cpu")
            end
            local moments = optimizer:state_dict().states
            for _, moment in ipairs(moments) do
                assert(moment.step == 2)
                moment.first, moment.second = moment.first:to("cpu"), moment.second:to("cpu")
            end
            return { loss = total, input = input.grad:to("cpu"), deltas = deltas, gradients = gradients, moments = moments }
        end)
    end

    local full = run(features, { batch_size })
    for _, sizes in ipairs({ { 4 }, { 1, 3 }, { 2, 2 }, { 1, 1, 1, 1 } }) do
        local split = run(noisy, sizes)
        local label = table.concat(sizes, "+")
        local loss_error = math.abs(full.loss - split.loss)
        assert(loss_error <= 2e-6, "loss changed with split " .. label)
        sm.no_grad(function()
            for row, length in ipairs(lengths) do
                if length < lengths[batch_size] then
                    local padding = split.input:select(1, row):slice(1, length + 1, lengths[batch_size])
                    assert(padding:abs():max():get() == 0, "padded input received a gradient")
                end
            end
            local maximum = { input = errors(full.input, split.input), gradient = 0, delta = 0, first = 0, second = 0 }
            for i = 1, #full.gradients do
                maximum.gradient = math.max(maximum.gradient, (errors(full.gradients[i], split.gradients[i])))
                maximum.delta = math.max(maximum.delta, (errors(full.deltas[i], split.deltas[i])))
                maximum.first = math.max(maximum.first, (errors(full.moments[i].first, split.moments[i].first)))
                maximum.second = math.max(maximum.second, (errors(full.moments[i].second, split.moments[i].second)))
            end
            print(("%s split %s | loss %.8g | input gradient %.8g | parameter gradient %.8g | AdamW delta %.8g | moments %.8g, %.8g")
                :format(device, label, loss_error, maximum.input, maximum.gradient, maximum.delta, maximum.first, maximum.second))
            assert(maximum.input <= 2e-6 and maximum.gradient <= 2e-6 and maximum.delta <= 2e-6
                and maximum.first <= 2e-7 and maximum.second <= 2e-8, "optimizer replay changed with split " .. label)
        end)
    end
    print("PASS frozen speech update with nonzero padding and three microbatch splits on " .. device)
end

local function verify_encoder_gradients(directory)
    local dataset = speech.open(directory .. "/batch.cache", "cpu")
    local features, targets, lengths = dataset.batches(batch_size)()
    dataset.close()
    assert(dataset.count == batch_size, "expected a batch of four")
    local model, parameters, optimizer = training("cpu")
    load_initial(directory, optimizer)
    features:requires_grad_()
    local logits, encoded = model(features, lengths)
    local _, reference_gradient = ctc_reference(logits, targets, encoded, speech.blank)
    sm.nn.ctc_loss(logits, targets, encoded, speech.blank):backward()

    local input, shape = reference.values(features), features:shape()
    local weights, seed_gradient = {}, reference.values(reference_gradient)
    for i, parameter in ipairs(parameters) do weights[i] = reference.values(parameter) end

    local function objective(data)
        local stages = encoder_reference(data, shape, lengths, weights)
        return reference.dot(stages[#stages].values, seed_gradient)
    end

    -- Hold the independent CTC derivative fixed to check its propagation through
    -- the encoder. Align each direction with the gradient to avoid cancellation.
    local function check_direction(name, values, gradient, evaluate)
        local epsilon = 1e-7
        local plus, minus, analytic = {}, {}, 0
        for i, value in ipairs(values) do
            local change = gradient[i] < 0 and -epsilon or epsilon
            plus[i], minus[i] = value + change, value - change
            analytic = analytic + math.abs(gradient[i])
        end
        local numeric = (evaluate(plus) - evaluate(minus)) / (2 * epsilon)
        local error = math.abs(numeric - analytic)
        print(("Encoder gradient %s | autograd %.9g | finite difference %.9g | abs error %.3g | relative %.3g")
            :format(name, analytic, numeric, error, error / math.max(analytic, 1e-15)))
        assert(analytic > 0 and error <= 1e-7 + 7e-4 * analytic, name .. " exceeded directional gradient tolerance")
    end

    io.stdout:setvbuf("line")
    check_direction("input features", input, reference.values(features.grad), objective)
    for i, name in ipairs(parameter_names) do
        local original = weights[i]
        check_direction(name, original, reference.values(parameters[i].grad), function(values)
            weights[i] = values
            return objective(input)
        end)
        weights[i] = original
    end
    print("PASS independent float64 encoder directions for the input and all eight parameters")
end

local function verify(directory, device, device_alignment)
    assert(device == "cpu" or device == "cuda", "expected CPU or CUDA")
    local dataset = speech.open(directory .. "/batch.cache", "cpu")
    local features, targets, lengths, records = dataset.batches(dataset.count)()
    dataset.close()
    assert(lengths[1] < lengths[#lengths], "expected a padded batch")

    local function run(kind)
        local before, checked
        local function observe(encoded, ...)
            verify_encoder(features, lengths, before, { ... }, encoded)
            checked = true
        end
        local model, parameters, optimizer = training(kind, kind == "cpu" and observe or nil)
        load_initial(directory, optimizer)
        local input = features:to(kind):requires_grad_()
        before = sm.no_grad(function()
            local copy = {}
            for i, parameter in ipairs(parameters) do copy[i] = parameter:to("cpu") end
            return copy
        end)
        local loss, logits, lengths_out = step(model, optimizer, input, targets, lengths)
        assert(kind ~= "cpu" or checked, "encoder stages were not checked")
        return sm.no_grad(function()
            local updates, gradients = {}, {}
            for i, parameter in ipairs(parameters) do
                updates[i] = parameter:to("cpu") - before[i]
                gradients[i] = parameter.grad:to("cpu")
            end
            local moments = optimizer:state_dict().states
            for _, moment in ipairs(moments) do
                assert(moment.step == 2)
                moment.first, moment.second = moment.first:to("cpu"), moment.second:to("cpu")
            end
            return { loss = loss, logits = logits:to("cpu"), lengths = lengths_out, state = moments,
                updates = updates, gradients = gradients, input_gradient = input.grad:to("cpu") }
        end)
    end

    local cpu = run("cpu")
    local valid = cpu.lengths
    local gold_loss, gold_gradient = ctc_reference(cpu.logits, targets, valid, speech.blank)
    local host_loss, host_gradient = ctc(cpu.logits, targets, valid, "cpu")
    local actual = device == "cuda" and run("cuda")
    local device_loss, device_gradient
    if actual then device_loss, device_gradient = ctc(cpu.logits, targets, valid, device) end
    sm.no_grad(function()
        local padded = 0
        for i, frames in ipairs(valid) do
            local repeats = 0
            for j = 2, #targets[i] do
                if targets[i][j] == targets[i][j - 1] then repeats = repeats + 1 end
            end
            assert(speech.text(targets[i]) == records[i].text and frames == math.ceil(lengths[i] / 2)
                and frames >= #targets[i] + repeats)
            padded = padded + valid[#valid] - frames
            print(("Batch | %s | %d input frames | %d encoder frames | %d labels | %d adjacent repeats")
                :format(records[i].id, lengths[i], frames, #targets[i], repeats))
            for frame = frames + 1, cpu.logits:shape()[2] do
                local row = host_gradient:select(1, i):select(1, frame)
                assert(row:abs():max():get() == 0, "padded CTC frame has a gradient")
            end
        end
        print(("CTC | reference %.9f | CPU %.9f | padded output frames %d"):format(gold_loss, host_loss, padded))
        assert(math.abs(host_loss - gold_loss) < 1e-6 and cpu.loss == host_loss)
        compare("CTC CPU logits gradient vs Lua reference", gold_gradient, host_gradient, 1e-7, 1e-6)

        if actual then
            assert(table.concat(actual.lengths, ",") == table.concat(valid, ","))
            local loss_error = math.abs(device_loss - host_loss)
            local grad_error = (device_gradient - host_gradient):abs():max():get()
            assert(loss_error <= (device_alignment and 1e-6 or 0) and grad_error <= (device_alignment and 1e-7 or 0))
            print(("CTC CUDA tensor | loss %.9f | loss error %.8g | gradient error %.8g")
                :format(device_loss, loss_error, grad_error))
            print(("End-to-end loss | CPU %.9f | CUDA %.9f"):format(cpu.loss, actual.loss))
            assert(math.abs(cpu.loss - actual.loss) < 2e-5)
            compare("Encoder logits", cpu.logits, actual.logits, 3e-4, 2e-5)
            compare("Input feature gradient", cpu.input_gradient, actual.input_gradient, 1e-6, 2e-3)
            for i, name in ipairs(parameter_names) do
                compare(name .. " gradient", cpu.gradients[i], actual.gradients[i], 2e-4, 2e-3)
                compare(name .. " update", cpu.updates[i], actual.updates[i], 1e-5, 2e-3)
                compare(name .. " first moment", cpu.state[i].first, actual.state[i].first, 2e-5, 2e-3)
                compare(name .. " second moment", cpu.state[i].second, actual.state[i].second, 2e-6, 2e-3)
            end
        end
    end)
    print("PASS frozen speech batch and optimizer update on " .. device)
end

if arg[1] == "capture" then
    capture(assert(arg[2]), assert(arg[3]), arg[4], arg[5] and assert(tonumber(arg[5])) or batch_size)
elseif arg[1] == "verify" then
    verify(assert(arg[2]), arg[3] or "cpu", arg[4] == "device-alignment")
elseif arg[1] == "batch-split" then
    verify_splits(assert(arg[2]), arg[3] or "cpu")
elseif arg[1] == "encoder-gradients" then
    verify_encoder_gradients(assert(arg[2]))
else
    error("expected capture, verify, batch-split or encoder-gradients")
end
