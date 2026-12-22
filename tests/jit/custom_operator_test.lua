-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local device = arg[1] or "cpu"

local function tensor(values, shape, tracked)
    return sm.tensor(values, shape, { device = device, requires_grad = tracked })
end

local captured, inferred, executed = 0, 0, 0
local view = sm.register_op("jit_test::tail", {
    aliases = { input = 1, kind = "view" },
    infer = function(x)
        inferred = inferred + 1
        return x:slice(1, 2)
    end,
    forward = { [device] = function(_, x) return x:slice(1, 2) end },
})
local increment = sm.register_op("jit_test::increment_", {
    mutates = { 1 },
    aliases = { input = 1, kind = "identity" },
    forward = { [device] = function(_, x)
        executed = executed + 1
        return x:add_(3)
    end },
})

local step = sm.jit(function(x)
    captured = captured + 1
    local tail = view(x)
    local before = (tail * 2 + 1) * 2
    assert(increment(tail) == tail)
    increment(tail) -- Retain this mutation even though its result is unused.
    local after = (x * 2 + 1) * 2
    return x, tail, before, after
end)
local input = tensor({ 1, 2, 3 })
local identity, tail, before, after = step(input)
assert(identity == input and tail ~= input and input:version() == 2 and tail:version() == 2)
check.tensor(before, { 2 }, { 10, 14 })
check.tensor(after, { 3 }, { 6, 34, 38 })
check.tensor(tail, { 2 }, { 8, 9 })

-- Same signature, different storage and offset. The compiled view is relative to its input.
local base = tensor({ 1, 4, 5, 6, 7 })
local shifted = base:slice(1, 2, 4)
local same, shifted_tail, old, new = step(shifted)
assert(same == shifted and base:version() == 2 and shifted_tail:version() == 2)
assert(captured == 1 and inferred == 1 and executed == 4)
check.tensor(old, { 2 }, { 22, 26 })
check.tensor(new, { 3 }, { 18, 46, 50 })
check.tensor(base, { 5 }, { 1, 4, 11, 12, 7 })

local tracked = tensor({ 1, 4, 5 }, { 3 }, true)
local increment_all = sm.jit(function(x) return increment(x) end)
local loss = (tracked * tracked):sum()
check.fails("tracked mutations require no_grad", function() increment_all(tracked) end)
assert(tracked:version() == 0 and tracked:get(2) == 4)
assert(sm.no_grad(increment_all, tracked) == tracked and tracked:version() == 1)
check.fails("was modified in place", function() loss:backward() end)

local bump_and_copy = sm.register_op("jit_test::bump_and_copy", {
    mutates = { 1 },
    infer = function(x) return { shape = x:shape() } end,
    forward = { [device] = function(_, x, y, flag, spare)
        assert(flag == false and spare == nil)
        x:add_(y)
        return x * 2
    end },
})
local update = sm.jit(function(a, b) return bump_and_copy(a, b, false, nil) end)
local left, right = tensor({ 1, 2 }), tensor({ 3, 4 })
check.tensor(update(left, right), { 2 }, { 8, 12 })
assert(left:version() == 1 and right:version() == 0)
local overlapping = left:slice(1, 1, 2)
check.fails("writable input shares storage with a read-only input", function() update(left, overlapping) end)
assert(left:version() == 1)

local wrong_offset = sm.register_op("jit_test::wrong_offset", {
    aliases = { input = 1, kind = "view" },
    infer = function(x) return x:slice(1, 1, 2) end,
    forward = { [device] = function(_, x) return x:slice(1, 2, 3) end },
})
check.fails("jit_test::wrong_offset output offset mismatch with infer", function()
    sm.jit(function(x) return wrong_offset(x) end)(input)
end)

local wrong_stride = sm.register_op("jit_test::wrong_stride", {
    aliases = { input = 1, kind = "view" },
    infer = function() return { shape = { 2 }, strides = { 1 } } end,
    forward = { [device] = function(_, x) return x:slice(1, 1, 3, 2) end },
})
check.fails("jit_test::wrong_stride output strides mismatch with infer", function()
    sm.jit(function(x) return wrong_stride(x) end)(input)
end)

local data_dependent = sm.register_op("jit_test::data_dependent", {
    infer = function(x) return { shape = x:shape() } end,
    forward = { [device] = function(_, x)
        if x:get(1) == 0 then return x:slice(1, 1, 1):clone() end
        return x:clone()
    end },
})
local guarded = sm.jit(function(x) return data_dependent(x) + 2 end)
check.tensor(guarded(tensor({ 1, 2 })), { 2 }, { 3, 4 })
check.fails("jit_test::data_dependent output shape mismatch with infer", function() guarded(tensor({ 0, 2 })) end)
check.tensor(guarded(tensor({ 5, 6 })), { 2 }, { 7, 8 })

local skipped = 0
local bad_infer = sm.register_op("jit_test::bad_infer", {
    infer = function(x) return { shape = { x:get(1) } } end,
    forward = { [device] = function(_, x)
        skipped = skipped + 1
        return x * 2
    end },
})
check.fails("reading tensor values is unavailable inside operator inference", function()
    sm.jit(function(x) return bad_infer(x) end)(input)
end)
assert(skipped == 0)
check.fails("jit_test::increment_ is unavailable inside sm.vmap", function()
    sm.vmap(function(x) return increment(x) end)(tensor({ 1, 2 }, { 2, 1 }))
end)
assert(executed == 5)

print("PASS " .. device .. " compiled custom operators, mutation order, alias identity, and metadata guards")
