-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function log_softmax(row)
    local maximum = row[1]
    for _, value in ipairs(row) do if value > maximum then maximum = value end end
    local total = 0
    for _, value in ipairs(row) do total = total + math.exp(value - maximum) end
    local output = {}
    for index, value in ipairs(row) do output[index] = value - maximum - math.log(total) end
    return output
end
local function logadd(a, b)
    if a == -math.huge then return b end
    if b == -math.huge then return a end
    local m = math.max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))
end
local function collapse(path, blank)
    local output = {}
    local previous
    for _, token in ipairs(path) do
        if token ~= blank and token ~= previous then output[#output + 1] = token end
        previous = token
    end
    return output
end
local function brute_force(rows, classes, blank)
    local scores, paths = {}, {}
    local function recurse(frame, path, score)
        if frame > #rows then
            local prefix = collapse(path, blank)
            local key = table.concat(prefix, ",")
            paths[key] = prefix
            scores[key] = logadd(scores[key] or -math.huge, score)
            return
        end
        for class = 1, classes do
            path[frame] = class
            recurse(frame + 1, path, score + rows[frame][class])
        end
    end
    recurse(1, {}, 0)
    local best_key, best_score
    for key, score in pairs(scores) do
        if best_key == nil or score > best_score + 1e-12
            or (math.abs(score - best_score) <= 1e-12 and key < best_key) then
            best_key, best_score = key, score
        end
    end
    return paths[best_key]
end
local logits = sm.tensor({
    0.7, 0.1, -0.2,
    -0.1, 0.9, 0.2,
    0.8, 0.3, -0.4,
    -0.3, 0.2, 0.7,
    0.5, -0.2, 0.1,
    0.1, 0.4, 0.8,
}, { 2, 3, 3 }, { dtype = "float64" })
local rows = {}
for frame = 1, 3 do rows[frame] = log_softmax({ logits:get(1, frame, 1), logits:get(1, frame, 2), logits:get(1, frame, 3) }) end
local decoded = sm.nn.ctc_beam_decode(logits, { 3, 2 }, 1, { beam_size = 32 })
local expected = brute_force(rows, 3, 1)
assert(table.concat(decoded[1], ",") == table.concat(expected, ","), "beam path differs from brute force")
assert(sm.ctc_beam_decode == sm.nn.ctc_beam_decode and sm.nn.functional.ctc_beam_decode ~= nil)
local lengths = sm.nn.ctc_beam_decode(logits, { 0, 0 }, 1, { beam_size = 2 })
assert(#lengths == 2 and #lengths[1] == 0 and #lengths[2] == 0)
check.fails("beam_size must be a positive exact integer", function()
    sm.nn.ctc_beam_decode(logits, nil, 1, { beam_size = 0 })
end)
check.fails("unknown CTC beam decode option", function()
    sm.nn.ctc_beam_decode(logits, nil, 1, { top_paths = 2 })
end)
check.fails("options must be a table", function() sm.nn.ctc_beam_decode(logits, nil, 1, 2) end)
check.fails("CTC blank", function() sm.nn.ctc_beam_decode(logits, nil, 4) end)
print("PASS CTC beam decoding matches brute-force prefix probabilities, lengths, and validation")
