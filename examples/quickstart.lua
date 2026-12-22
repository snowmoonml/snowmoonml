-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "expected cpu or cuda")
if device == "cuda" then
    local available, reason = sm.cuda.is_available()
    assert(available, reason)
end

-- Two labeled points. Transfer the transposed view and train on the device.
local inputs = sm.tensor({ 2, -1, 1, -2 }, { 2, 2 }):transpose(1, 2):to(device)
local targets = sm.indices({ 1, 2 }, nil, { device = device })
local weights = sm.zeros({ 2, 2 }, { device = device, requires_grad = true })
local optimizer = sm.optim.SGD({ weights }, { lr = 0.25 })

local function loss()
    return sm.nn.cross_entropy(inputs:matmul(weights), targets)
end

local initial = sm.no_grad(loss):get()
assert(math.abs(initial - math.log(2)) < 1e-6, "expected uniform initial predictions")
for step = 1, 20 do
    optimizer:zero_grad()
    loss():backward()
    if step == 1 then
        local gradient = weights.grad:to("cpu")
        for row = 1, 2 do
            assert(math.abs(gradient:get(row, 1) + 0.75) < 1e-6, "wrong class-one gradient")
            assert(math.abs(gradient:get(row, 2) - 0.75) < 1e-6, "wrong class-two gradient")
        end
    end
    optimizer:step()
end
local final = sm.no_grad(loss):get()
assert(final >= 0 and final < 0.03, "training did not learn the two labels")
local logits = sm.no_grad(sm.matmul, inputs, weights):to("cpu")
assert(logits:get(1, 1) > logits:get(1, 2) and logits:get(2, 2) > logits:get(2, 1),
    "expected both points to be classified correctly")
print(("%s | loss %.6f -> %.6f | 2/2 correct"):format(device, initial, final))
