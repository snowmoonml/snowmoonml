-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local speech = require("examples.asr.librispeech_data")
local metrics = require("examples.asr.metrics")
local acoustic_model = require("examples.asr.asr_model")

return function(device)
    local function tensor(values, shape)
        return sm.tensor(values, shape, { device = device })
    end
    local logits = tensor({ 0, 0, 0, 0, 0, 0 }, { 1, 2, 3 }):requires_grad_()
    local loss = sm.nn.ctc_loss(logits, { { 2 } })
    assert(loss:device() == device and math.abs(loss:get() - math.log(3)) < 1e-6)
    loss:backward()
    check.tensor(logits.grad, { 1, 2, 3 }, { 0, -1 / 3, 1 / 3, 0, -1 / 3, 1 / 3 }, 1e-6)

    local padded = tensor({ 0, 0, 0, 0, 0, 0, 0, 0, 0 }, { 1, 3, 3 }):requires_grad_()
    local repeats = sm.nn.ctc_loss(padded, { { 2, 2 } })
    assert(math.abs(repeats:get() - 1.5 * math.log(3)) < 1e-6)
    check.fails("too short", function() sm.nn.ctc_loss(padded, { { 2, 2 } }, { 2 }) end)
    sm.nn.ctc_loss(padded, { { 2 } }, { 2 }):backward()
    check.tensor(padded.grad, { 1, 3, 3 }, { 0, -1 / 3, 1 / 3, 0, -1 / 3, 1 / 3, 0, 0, 0 }, 1e-6)
    check.fails("cannot contain blanks", function() sm.nn.ctc_loss(padded, { { 1 } }) end)

    local exact = tensor({ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, { 1, 5, 3 }):requires_grad_()
    local unique = sm.nn.ctc_loss(exact, { { 2, 2, 3 } }, { 4 })
    assert(math.abs(unique:get() - 4 * math.log(3) / 3) < 1e-6)
    unique:backward(nil, { retain_graph = true })
    check.tensor(exact.grad, { 1, 5, 3 }, {
        1 / 9, -2 / 9, 1 / 9, -2 / 9, 1 / 9, 1 / 9,
        1 / 9, -2 / 9, 1 / 9, 1 / 9, 1 / 9, -2 / 9, 0, 0, 0,
    }, 1e-6)
    local first_gradient = exact.grad
    exact:zero_grad()
    local seeded = unique * -2.5
    seeded:backward(nil, { retain_graph = device == "cpu" })
    assert((exact.grad - first_gradient * -2.5):abs():max():get() < 1e-6)
    local evaluated = sm.no_grad(sm.nn.ctc_loss, exact, { { 2, 2, 3 } }, { 4 })
    assert(not evaluated:requires_grad() and evaluated:get() == unique:get())
    if device == "cpu" then
        sm.no_grad(exact.set_, exact, 1, 1, 1, 1)
        check.fails("modified in place", function() unique:backward() end)
    end
    local empty = tensor({}, { 1, 0, 3 })
    assert(sm.nn.ctc_loss(empty, { {} }):get() == 0)

    local forced = tensor({ -math.huge, 0, -math.huge, 0, -math.huge, 0 }, { 1, 3, 2 }):requires_grad_()
    check.fails("no finite alignment", function() sm.nn.ctc_loss(forced, { { 2, 2 } }) end)
    check.fails("no finite alignment", function() sm.no_grad(sm.nn.ctc_loss, forced, { { 2, 2 } }) end)
    local sole = sm.nn.ctc_loss(forced, { { 2 } })
    assert(sole:get() == 0)
    sole:backward()
    check.tensor(forced.grad, { 1, 3, 2 }, { 0, 0, 0, 0, 0, 0 })

    local samples, labels, lengths, expected = {}, {}, {}, {}
    local frame_gradient = { 0, -1 / 27, 1 / 27 }
    for i = 1, 9 do
        labels[i], lengths[i] = i == 5 and {} or { 2 }, i == 5 and 0 or 2
        for j = 1, 6 do
            samples[#samples + 1] = 0
            expected[#expected + 1] = i == 5 and 0 or frame_gradient[(j - 1) % 3 + 1]
        end
    end
    local mixed = tensor(samples, { 9, 2, 3 }):requires_grad_()
    local mixed_loss = sm.nn.ctc_loss(mixed, labels, lengths)
    assert(math.abs(mixed_loss:get() - 8 * math.log(3) / 9) < 1e-6)
    mixed_loss:backward()
    check.tensor(mixed.grad, { 9, 2, 3 }, expected, 1e-6)

    local function padded_batch(time, padding)
        local active, data = { 4, 2, 0 }, {}
        for row, length in ipairs(active) do
            for frame = 1, time do
                for class = 1, 3 do
                    data[#data + 1] = frame <= length and math.sin(row + frame * class) or padding
                end
            end
        end
        local input = tensor(data, { 3, time, 3 }):requires_grad_()
        local score = sm.nn.ctc_loss(input, { { 2, 2, 3 }, { 3 }, {} }, active)
        score:backward()
        return score:get(), input.grad:to("cpu"), active
    end

    local original, original_gradient = padded_batch(4, 0)
    local extended, extended_gradient, active = padded_batch(7, 0 / 0)
    assert(original == extended, "extra padded logits changed the mixed CTC loss")
    for row, length in ipairs(active) do
        for frame = 1, 7 do
            for class = 1, 3 do
                local expected_value = frame <= length and original_gradient:get(row, frame, class) or 0
                assert(extended_gradient:get(row, frame, class) == expected_value,
                    "extra padded logits changed a CTC gradient")
            end
        end
    end

    local values = {}
    for i = 1, 24 do values[i] = math.sin(i) end
    local input = tensor(values, { 2, 3, 4 }):transpose(2, 3)
    check.gradient(function(value)
        return sm.nn.ctc_loss(value, { { 1, 1 }, {} }, { 4, 2 }, 3)
    end, { input })

    local targets = { { 2 } }
    local snapshot = sm.grad(function(value)
        local score = sm.nn.ctc_loss(value, targets)
        targets[1][1] = 3
        return score
    end)(logits)
    check.tensor(snapshot, { 1, 2, 3 }, { 0, -1 / 3, 1 / 3, 0, -1 / 3, 1 / 3 }, 1e-6)

    -- Forward-mode derivative of the scalar CTC objective and finite-difference parity.
    local jvp_values, jvp_direction = {}, {}
    for i = 1, 18 do
        jvp_values[i] = math.sin(i * 0.37)
        jvp_direction[i] = math.cos(i * 0.21)
    end
    local jvp_input = tensor(jvp_values, { 1, 3, 6 })
    local jvp_tangent = tensor(jvp_direction, { 1, 3, 6 })
    local jvp_targets = { { 2, 4 } }
    local value, directional = sm.jvp(function(value)
        return sm.nn.ctc_loss(value, jvp_targets)
    end, { jvp_input }, { jvp_tangent })
    local reference_grad = sm.grad(function(value)
        return sm.nn.ctc_loss(value, jvp_targets)
    end)(jvp_input)
    assert((directional - (reference_grad * jvp_tangent):sum()):abs():max():get() <= 2e-6,
        "CTC forward-mode derivative disagrees with reverse gradient")
    local step = 1e-3
    local high = sm.nn.ctc_loss(jvp_input + step * jvp_tangent, jvp_targets)
    local low = sm.nn.ctc_loss(jvp_input - step * jvp_tangent, jvp_targets)
    assert(math.abs(directional:get() - (high:get() - low:get()) / (2 * step)) <= 2e-4,
        "CTC forward-mode derivative disagrees with finite difference")
    assert(math.abs(value:get() - sm.nn.ctc_loss(jvp_input, jvp_targets):get()) <= 1e-5,
        "CTC forward-mode primal value differs from eager loss")
    local hessian_tangent = sm.grad(function(input_value)
        local _, derivative = sm.jvp(function(inner)
            return sm.nn.ctc_loss(inner, jvp_targets)
        end, { input_value }, { jvp_tangent })
        return derivative
    end)(jvp_input)
    assert(hessian_tangent:isfinite():all():get())
    local eps_h = 1e-4
    local upper_grad = sm.grad(function(inner)
        return sm.nn.ctc_loss(inner, jvp_targets)
    end)((jvp_input + eps_h * jvp_tangent):detach())
    local lower_grad = sm.grad(function(inner)
        return sm.nn.ctc_loss(inner, jvp_targets)
    end)((jvp_input - eps_h * jvp_tangent):detach())
    local hessian_numeric = (upper_grad - lower_grad) / (2 * eps_h)
    assert((hessian_tangent - hessian_numeric):abs():max():get() <= 3e-4,
        "CTC Hessian-vector product disagrees with finite differences")
    local tracked_input = sm.tensor(jvp_values, { 1, 3, 6 }, { device = device, requires_grad = true })
    local tracked_value, tracked_direction = sm.jvp(function(inner)
        return sm.nn.ctc_loss(inner, jvp_targets)
    end, { tracked_input }, { jvp_tangent })
    assert(tracked_value:get() == value:get())
    tracked_direction:backward()
    assert(tracked_input.grad ~= nil)
    assert((tracked_input.grad:to("cpu") - hessian_tangent:to("cpu")):abs():max():get() <= 2e-5)

    local decoded = tensor({ 0, 3, 0, 0, 2, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 3, 0 }, { 1, 6, 3 })
    assert(table.concat(sm.nn.ctc_decode(decoded, { 5 })[1], ",") == "2,2,3")
    local tokens, blanks = sm.nn.ctc_decode(decoded, { 5 }, 2, true)
    assert(table.concat(tokens[1], ",") == "1,3" and blanks[1] == 3)
    local _, empty_blanks = sm.nn.ctc_decode(empty, nil, nil, true)
    assert(empty_blanks[1] == 0)
    assert(#sm.nn.ctc_decode(empty)[1] == 0)
    local edits, words = sm.data.word_errors("THE RED FROG", "THE BLUE SMALL FROG")
    assert(edits == 2 and words == 3)
    assert(sm.data.word_errors("A B", "") == 2 and sm.data.word_errors("", "A B") == 2)
    local frames = { 2, 1, 2, 3, 1, 2, 1, 1, 1, 2, 2, 2 }
    local scores = {}
    for _, label in ipairs(frames) do
        for class = 1, speech.classes do scores[#scores + 1] = class == label and 1 or 0 end
    end
    local total = metrics.new()
    metrics.add(total, tensor(scores, { 2, 6, speech.classes }), { 5, 3 },
        { { 2, speech.classes, 3 }, { 2 } }, { { text = "A B", id = "first" }, { text = "A", id = "second" } })
    assert(total.frames == 8 and total.blanks == 5 and total.empty == 1)
    assert(total.char_errors == 2 and total.characters == 4 and total.decoded_characters == 3)
    assert(total.word_errors == 3 and total.words == 3 and total.utterances == 2)

    local model = acoustic_model(1, 3, device)
    local clean = tensor({ 1, 2, 0, 0, 5, 4, 3, 2 }, { 2, 4, 1 })
    local noisy = tensor({ 1, 2, 20, -20, 5, 4, 3, 2 }, { 2, 4, 1 }):requires_grad_()
    local valid = { 2, 4 }
    local expected = sm.no_grad(model.forward, model, clean, valid)
    local prediction, encoded = model(noisy, valid)
    assert((prediction - expected):abs():max():get() == 0, "padded features changed the encoder output")
    sm.nn.ctc_loss(prediction, { { 2 }, { 3 } }, encoded):backward()
    assert(noisy.grad:get(1, 3, 1) == 0 and noisy.grad:get(1, 4, 1) == 0, "padded features received a gradient")
    print("PASS " .. device .. " CTC alignments, numerical gradients, decoding, and word errors")
end
