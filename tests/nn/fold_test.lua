-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local input = sm.tensor({ 1, 2, 3, 4 }, { 1, 2, 2, 1 })
local unfold = sm.nn.Unfold2d({ 2, 2 })
local patches = unfold(input)
assert(patches:shape()[1] == 1 and patches:shape()[2] == 1 and patches:shape()[3] == 1
    and patches:shape()[4] == 2 and patches:shape()[5] == 2 and patches:shape()[6] == 1)
check.tensor(patches, { 1, 1, 1, 2, 2, 1 }, { 1, 2, 3, 4 }, 0)
local functional = sm.nn.unfold2d(input, { 2, 2 })
check.tensor(functional, { 1, 1, 1, 2, 2, 1 }, { 1, 2, 3, 4 }, 0)
local fold = sm.nn.Fold2d({ 2, 2 }, { 2, 2 })
local rebuilt = fold(patches)
check.tensor(rebuilt, { 1, 2, 2, 1 }, { 1, 2, 3, 4 }, 0)
local functional_fold = sm.nn.fold2d(patches, { 2, 2 }, { 2, 2 })
check.tensor(functional_fold, { 1, 2, 2, 1 }, { 1, 2, 3, 4 }, 0)
local padded = sm.nn.unfold2d(input, { 2, 2 }, { padding = { 1, 1 } })
assert(padded:shape()[2] == 3 and padded:shape()[3] == 3)
local grad = sm.grad(function(x)
    return sm.sum(sm.nn.fold2d(sm.nn.unfold2d(x, { 2, 2 }), { 2, 2 }, { 2, 2 }))
end)(input)
assert(grad:shape()[1] == 1 and grad:shape()[2] == 2 and grad:shape()[3] == 2 and grad:shape()[4] == 1)
check.fails("rank-4 input", function() unfold(sm.tensor({ 1, 2 })) end)
check.fails("rank-6 unfolded patches", function() fold(input) end)
check.fails("unknown Unfold2d option", function() sm.nn.Unfold2d(2, { bogus = 1 }) end)
check.fails("kernel shape does not match", function()
    sm.nn.Fold2d({ 2, 2 }, { 3, 3 })(patches)
end)
-- 1D and 3D unfold/fold modules and functional forms.
local signal = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 4, 2 })
local unfold1 = sm.nn.Unfold1d(2, { stride = 1 })
local patches1 = unfold1(signal)
check.tensor(patches1, { 1, 3, 2, 2 }, { 1, 2, 3, 4, 3, 4, 5, 6, 5, 6, 7, 8 }, 0)
local fold1 = sm.nn.Fold1d(4, 2, { stride = 1 })
check.tensor(fold1(patches1), { 1, 4, 2 }, { 1, 2, 6, 8, 10, 12, 7, 8 }, 0)
check.tensor(sm.nn.unfold1d(signal, 2, { stride = 1 }), { 1, 3, 2, 2 },
    { 1, 2, 3, 4, 3, 4, 5, 6, 5, 6, 7, 8 }, 0)
check.tensor(sm.nn.fold1d(patches1, 4, 2, { stride = 1 }), { 1, 4, 2 },
    { 1, 2, 6, 8, 10, 12, 7, 8 }, 0)
local grad1 = sm.grad(function(x) return sm.nn.fold1d(sm.nn.unfold1d(x, 2, { stride = 1 }), 4, 2,
    { stride = 1 }):sum() end)(signal)
assert(grad1:shape()[1] == 1 and grad1:shape()[2] == 4 and grad1:shape()[3] == 2)
check.fails("rank-3 input", function() unfold1(sm.tensor({ 1, 2 }, { 1, 2 })) end)
check.fails("rank-4 unfolded patches", function() fold1(signal) end)
check.fails("kernel shape does not match", function()
    sm.nn.Fold1d(4, 3, { stride = 1 })(patches1)
end)
check.fails("unknown Unfold1d option", function() sm.nn.Unfold1d(2, { bogus = 1 }) end)

local volume = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 })
local unfold3 = sm.nn.Unfold3d(2)
local patches3 = unfold3(volume)
assert(table.concat(patches3:shape(), "x") == "1x1x1x1x2x2x2x1")
check.tensor(patches3, { 1, 1, 1, 1, 2, 2, 2, 1 }, { 1, 2, 3, 4, 5, 6, 7, 8 }, 0)
local fold3 = sm.nn.Fold3d({ 2, 2, 2 }, 2)
check.tensor(fold3(patches3), { 1, 2, 2, 2, 1 }, { 1, 2, 3, 4, 5, 6, 7, 8 }, 0)
check.tensor(sm.nn.unfold3d(volume, 2), { 1, 1, 1, 1, 2, 2, 2, 1 },
    { 1, 2, 3, 4, 5, 6, 7, 8 }, 0)
check.tensor(sm.nn.fold3d(patches3, { 2, 2, 2 }, 2), { 1, 2, 2, 2, 1 },
    { 1, 2, 3, 4, 5, 6, 7, 8 }, 0)
check.fails("rank-5 input", function() unfold3(signal) end)
check.fails("rank-8 unfolded patches", function() fold3(signal) end)
check.fails("kernel shape does not match", function()
    sm.nn.Fold3d({ 2, 2, 2 }, 3)(patches3)
end)
do
    local function check_mapped(module, input, label)
        local mapped = sm.vmap(function(sample) return module(sample) end)(sm.stack({ input, input }, 1))
        local expected = module(input)
        local shape = { 2 }
        for _, extent in ipairs(expected:shape()) do shape[#shape + 1] = extent end
        assert(table.concat(mapped:shape(), "x") == table.concat(shape, "x"), label .. " vmap shape")
        assert((mapped:select(1, 1) - expected):abs():max():get() == 0, label .. " vmap parity")
    end
    check_mapped(unfold1, signal, "Unfold1d")
    check_mapped(fold1, patches1, "Fold1d")
    check_mapped(unfold3, volume, "Unfold3d")
    check_mapped(fold3, patches3, "Fold3d")
    local compiled2 = sm.jit(function(value) return sm.nn.fold2d(sm.nn.unfold2d(value, { 2, 2 }), { 2, 2 }, { 2, 2 }) end)
    check.tensor(compiled2(input), { 1, 2, 2, 1 }, { 1, 2, 3, 4 }, 0)
    local mapped_functional = sm.vmap(function(value)
        return sm.nn.fold1d(sm.nn.unfold1d(value, 2, { stride = 1 }), 4, 2, { stride = 1 })
    end)(sm.stack({ signal, signal }, 1))
    assert(mapped_functional:shape()[1] == 2)
end
print("PASS Unfold1d/2d/3d and Fold1d/2d/3d modules, functional forms, padding, gradients, vmap, and validation")
