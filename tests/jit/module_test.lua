-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local device = arg[1] or "cpu"

local function tensor(values, shape)
    return sm.tensor(values, shape, { device = device })
end

local function equal(actual, expected)
    assert((actual - expected):abs():max():get() <= 2e-6)
end

local eager = sm.nn.BatchNorm(2, { device = device, epsilon = 1, momentum = 0.25 })
local norm = sm.nn.BatchNorm(2, { device = device, epsilon = 1, momentum = 0.25 })
local captures = 0
local model = sm.nn.Module(function(self, x)
    captures = captures + 1
    return self.norm(x)
end):register_module("norm", norm)
local compiled = sm.jit(model)
local x = tensor({ 1, 2, 3, 6 }, { 2, 2 })
local y = tensor({ 2, 5, 8, 9 }, { 2, 2 })
check.fails("BatchNorm needs a training mode", function() compiled(x) end)

model:train()
eager:train()
for i, batch in ipairs({ x, y, x }) do
    equal(compiled(batch), eager(batch))
    equal(norm.running_mean, eager.running_mean)
    equal(norm.running_var, eager.running_var)
    assert(norm.running_mean:version() == i and norm.running_var:version() == i)
end
assert(captures == 2)

-- The child can switch independently. Evaluation reads live statistics.
norm:eval()
eager:eval()
equal(compiled(x), eager(x))
assert(captures == 3 and norm.running_mean:version() == 3)
local state = eager:state_dict()
state.running_mean:add_(1)
state.weight:mul_(2)
norm:load_state_dict(state)
eager:load_state_dict(state)
equal(compiled(x), eager(x))
assert(captures == 3 and norm.running_mean:version() == 4)

local eval_only = sm.jit(model, { training = false })
local override = sm.nn.Module(function(_, batch) return compiled(batch) end)
model:train()
equal(eval_only(x), eager(x))
equal(override:call({ training = false }, x), eager(x))
assert(model:training_mode() and norm:training_mode() and norm.running_mean:version() == 4)

eager:train()
local saved_captures = captures
local forward = compiled(x)
local expected = eager(x)
equal(forward, expected)
assert(captures == saved_captures and norm.running_mean:version() == 5)
local weighted, eager_weighted = forward * y, expected * y
weighted:sum():backward()
eager_weighted:sum():backward()
equal(norm.weight.grad, eager.weight.grad)
equal(norm.bias.grad, eager.bias.grad)
assert(norm.running_mean:version() == 5 and norm.running_var:version() == 5)

local counter = sm.nn.Module(function(self, input)
    local previous = self.count * 1
    self:update_buffer("count", self.count + input)
    return previous, self.count
end):register_buffer("count", tensor({ 0 }, {}), { persistent = false })
local advance = sm.jit(counter)
for i = 1, 3 do
    local old, new = advance(tensor({ 2 }, {}))
    assert(old:get() == 2 * (i - 1) and new == counter.count and new:get() == 2 * i)
end
assert(counter.count:version() == 3 and next(counter:state_dict()) == nil)

local shared = sm.nn.Module(function(self, input) return self.norm:call({ training = false }, input) end)
    :register_module("norm", norm)
local old_version = norm.running_mean:version()
equal(sm.jit(shared)(x), eval_only(x))
assert(norm.running_mean:version() == old_version and norm:training_mode())

local frozen = sm.nn.BatchNorm(2, { device = device, affine = false, momentum = 0 }):train()
local compiled_frozen = sm.jit(frozen)
equal(compiled_frozen(x:cast("bfloat16")):cast("float32"), frozen(x:cast("bfloat16")):cast("float32"))
assert(frozen.running_mean:version() == 0)

local unpack_registered = sm.nn.Module(function(self, input) return input + self:parameters()[1] end)
local p = tensor({ 2 }, {})
unpack_registered:register_parameter("p", p)
local registered = sm.jit(unpack_registered)
assert(registered(tensor({ 3 }, {})):get() == 5)
unpack_registered.forward = function(self, input) return input * self.p end
assert(registered(tensor({ 3 }, {})):get() == 6)

local outsider = sm.nn.Module(function(_, input) return input end)
local bad = sm.nn.Module(function(_, input) return outsider(input) end)
check.fails("register child modules", function() sm.jit(bad)(x) end)
check.fails("compiled module", function()
    sm.jit(function(input) return counter:update_buffer("count", input) end)(tensor({ 1 }, {}))
end)
assert(counter.count:get() == 6)


do
    local live = sm.nn.Module(function(self, x) return self.scale * x end)
        :register_buffer("scale", tensor({ 2 }, {}))
    local compiled_live = sm.jit(live)
    local input = sm.tensor({ 3 }, {}, { device = device, requires_grad = true })
    local output = compiled_live(input)
    sm.no_grad(function() live.scale:set_(9) end)
    check.fails("mul saved input 1 was modified in place", function() output:sum():backward() end)
end
print("PASS " .. device .. " mode-aware module JIT, live buffers, state updates, and gradients")
