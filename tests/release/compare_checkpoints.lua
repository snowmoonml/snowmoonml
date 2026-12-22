-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local TinyGPT = require("examples.tiny_gpt.tiny_gpt_model")
local checkpoint = require("examples.training_checkpoint")

local function read(path)
    local model = TinyGPT(65, 32, 32, 4, "cpu")
    local parameters = model:parameters()
    local optimizer = sm.optim.AdamW(parameters, { lr = 0.003 })
    assert(checkpoint.load(path, parameters, optimizer) == 4, "expected four completed training steps")
    return parameters, optimizer:state_dict().states
end

local expected, expected_state = read(arg[1])
local actual, actual_state = read(arg[2])
local errors = { weights = 0, first = 0, second = 0 }
local violations = 0

local function compare(name, a, b)
    a, b = a:reshape({ a:numel() }), b:reshape({ b:numel() })
    for i = 1, a:numel() do
        local left, right = a:get(i), b:get(i)
        local difference = math.abs(left - right)
        if difference > 2e-6 + math.abs(left) * 1e-5 then violations = violations + 1 end
        errors[name] = math.max(errors[name], difference)
    end
end

local count = 0
for i, parameter in ipairs(expected) do
    local before, after = expected_state[i], actual_state[i]
    assert(before and after and before.step == 4 and after.step == 4)
    compare("weights", parameter, actual[i])
    compare("first", before.first, after.first)
    compare("second", before.second, after.second)
    count = count + parameter:numel()
end
print(("Checkpoint comparison | %d parameters | max deltas weights %.3g first moment %.3g second moment %.3g | out of tolerance %d")
    :format(count, errors.weights, errors.first, errors.second, violations))
assert(violations == 0, "checkpoint comparison exceeded tolerance")
