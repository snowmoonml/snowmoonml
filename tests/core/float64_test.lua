-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { dtype = "float64", device = device }
local tail = 2^-40
local function double(values, shape)
    return sm.tensor(values, shape, options)
end

local x = double({ 1 + tail, 1 - tail })
assert(x:dtype() == "float64" and x:get(1) == 1 + tail)
assert(sm.tensor({ 1 + tail }):get(1) == 1)
check.tensor(x - 1, { 2 }, { tail, -tail }, 0)
check.tensor((1 + tail) - x, { 2 }, { 0, 2 * tail }, 0)
check.tensor(x:cast("float32"), { 2 }, { 1, 1 }, 0)
assert(double({ 2^40, 1, -2^40 }):sum():get() == 1)
assert(x:mean():get() == 1 and x:min():get() == 1 - tail)
assert(x:max():get() == 1 + tail and tonumber(x:argmax():get()) == 1)
assert(double({}, { 0 }):sum():get() == 0)
local no_mean = double({}, { 0 }):mean():get()
assert(no_mean ~= no_mean)
local high_rank = x:reshape({ 1, 1, 1, 1, 1, 1, 1, 1, 2 })
check.tensor((high_rank - 1):sum(9), { 1, 1, 1, 1, 1, 1, 1, 1 }, { 0 }, 0)
local mask = sm.tensor({ true, false }, nil, { dtype = "bool", device = device })
check.tensor(sm.where(mask, x, -x), { 2 }, { 1 + tail, tail - 1 }, 0)

local wide = double({ 1, 1 }, { 2, 1 }):requires_grad_()
local narrow = x:clone():requires_grad_()
local output = (wide * narrow):sum()
output:backward()
assert(narrow.grad:dtype() == "float64")
check.tensor(narrow.grad, { 2 }, { 2, 2 }, 0)
check.tensor(wide.grad, { 2, 1 }, { 2, 2 }, 0)
local double_weight = double({ 1 + tail }):requires_grad_()
local float_weight = sm.ones({ 1 }, { device = device }):requires_grad_()
local joined = sm.concat({ double_weight, float_weight }, 1)
assert(joined:dtype() == "float64")
joined:cast("float32"):sum():backward()
assert(double_weight.grad:dtype() == "float64" and float_weight.grad:dtype() == "float32")
double_weight.grad = nil
(float_weight:cast("float64") * double_weight):sum():backward()
assert(float_weight.grad:dtype() == "float32" and float_weight.grad:get(1) == 2)
assert(double_weight.grad:get(1) == 1)

local a = double({ 1 + tail, 2, 3, 4 }, { 2, 2 })
local b = double({ 1, 0, 0, 1 }, { 2, 2 })
check.tensor(a:matmul(b), { 2, 2 }, { 1 + tail, 2, 3, 4 }, 0)
check.tensor(a:transpose(1, 2):matmul(b), { 2, 2 }, { 1 + tail, 3, 2, 4 }, 0)
check.tensor(a:expand({ 2, 2, 2 }):matmul(b), { 2, 2, 2 }, { 1 + tail, 2, 3, 4, 1 + tail, 2, 3, 4 }, 0)
local strided = double({ 1 + tail, 0, 2, 0, 3, 0, 4, 0 }, { 2, 4 }):slice(2, 1, 4, 2)
check.tensor(strided:matmul(b), { 2, 2 }, { 1 + tail, 2, 3, 4 }, 0)
check.tensor(x:matmul(double({ 1, -1 })), {}, { 2 * tail }, 0)
check.tensor(a:transpose(1, 2):clone():to("cpu"), { 2, 2 }, { 1 + tail, 3, 2, 4 }, 0)
local view_update = a:clone():transpose(1, 2):select(1, 1)
view_update:add_(tail)
check.tensor(view_update, { 2 }, { 1 + 2 * tail, 3 + tail }, 0)

local function cubic(z) return (z ^ 3):sum() end
local root = double({ 1 + tail })
local g = sm.grad(cubic)(root)
assert(g:dtype() == "float64" and g:get(1) == 3 * (1 + tail)^2)
assert(sm.grad(function(z) return sm.grad(cubic)(z):sum() end)(root):get(1) == 6 * (1 + tail))
local _, tangent = sm.jvp(cubic, { root }, { double({ 1 }) })
assert(tangent:dtype() == "float64" and tangent:get() == g:get(1))
check.fails("backward gradient must be float64", function()
    double({ 1, 2 }):requires_grad_():backward(sm.ones({ 2 }, { device = device }))
end)

assert(sm.testing.gradcheck(function(left, right)
    return sm.nn.softmax(left:transpose(1, 2):matmul(right) + x, 2)
end, { a, b }))
local scripted = sm.jit(function(z) return (z + (1 + tail) - 2):abs() * 2 end)
check.tensor(scripted(x), { 2 }, { 4 * tail, 0 }, 0)
check.fails("tensor dtypes must match", function() return x + x:cast("float32") end)
local sum_scan = sm.cumsum(x)
check.tensor(sum_scan, { 2 }, { 1 + tail, 2 }, 0)
local variance_input = double({ 1 - tail, 1 + tail }):requires_grad_()
local variance = variance_input:var(nil, false, 0)
assert(variance:get() == tail * tail)
assert(variance_input:std(nil, false, 0):get() == tail)
variance:backward()
check.tensor(variance_input.grad, { 2 }, { -tail, tail }, 0)
local gathered = sm.gather(x, 1, sm.indices({ 2, 1 }, nil, { device = device }))
check.tensor(gathered, { 2 }, { 1 - tail, 1 + tail }, 0)
local ordered, order_ids = double({ 3, 1, 2 }):sort()
check.tensor(ordered, { 3 }, { 1, 2, 3 }, 0)
check.tensor(order_ids, { 3 }, { 2, 3, 1 })

-- A regression whose target rounds to one in FP32.
local parameter = double({ 1 }):requires_grad_()
local target = double({ 1 + tail })
local optimizer = sm.optim.SGD({ parameter }, { lr = 0.25 })
local function step()
    local error_value = parameter - target
    local loss = (error_value * error_value):sum()
    loss:backward()
    optimizer:step()
    parameter.grad = nil
    return loss:get()
end
assert(step() == tail * tail and parameter:get(1) == 1 + tail / 2)
assert(step() == (tail / 2)^2)

local adaptive = sm.optim.AdamW({ parameter }, { lr = tail })
local loss = ((parameter - target)^2):sum()
loss:backward()
adaptive:step()
local state = adaptive:state_dict()
assert(state.states[1].first:dtype() == "float64" and state.states[1].second:dtype() == "float64")
local restored_optimizer = sm.optim.AdamW({ parameter }, { lr = tail })
restored_optimizer:load_state_dict(state)
assert(restored_optimizer:state_dict().states[1].first:get(1) == state.states[1].first:get(1))

if device == "cuda" then
    -- An otherwise eligible matrix shape must keep its FP64 arithmetic inside both scopes.
    local matrix = sm.full({ 8, 8 }, 1 + tail, options)
    if require("snowmoon.backend.cuda.matmul").supports_fast_bfloat16() then
        sm.matmul_precision("bfloat16", function()
            sm.autocast("bfloat16", function()
                assert(matrix:matmul(matrix):get(1, 1) == 8 + 16 * tail)
                assert(matrix:mean():dtype() == "float64")
                assert(sm.nn.silu(x):dtype() == "float64")
            end)
        end)
    end
end

print("PASS " .. device .. " float64 storage, math, strided and batched matmul, autodiff, gradcheck, and precision scopes")
