local sm = require("snowmoon")
local check = require("tests.check")
local speech = require("examples.asr.librispeech_data")
local metrics = require("examples.asr.metrics")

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
    local empty = tensor({}, { 1, 0, 3 })
    assert(sm.nn.ctc_loss(empty, { {} }):get() == 0)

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

    local decoded = tensor({ 0, 3, 0, 0, 2, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 3, 0 }, { 1, 6, 3 })
    assert(table.concat(sm.nn.ctc_decode(decoded, { 5 })[1], ",") == "2,2,3")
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
    print("PASS " .. device .. " CTC alignments, numerical gradients, decoding, and word errors")
end
