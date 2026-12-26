-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local sequence = sm.tensor({ 1, 2, 3, 4 }, { 1, 2, 2 })
local reflected1 = sm.nn.ReflectionPad1d(1)(sequence)
assert(reflected1:shape()[1] == 1 and reflected1:shape()[2] == 4 and reflected1:shape()[3] == 2)
check.tensor(reflected1, { 1, 4, 2 }, { 3, 4, 1, 2, 3, 4, 1, 2 }, 0)
local source = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 1, 3, 2 })
local rep = sm.nn.ReplicationPad1d({ 1, 2 })(source)
check.tensor(rep, { 1, 6, 2 }, { 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 5, 6 }, 0)
local reflect = sm.nn.ReflectionPad1d(1)(source)
check.tensor(reflect, { 1, 5, 2 }, { 3, 4, 1, 2, 3, 4, 5, 6, 3, 4 }, 0)

local volume = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 })
local reflected3 = sm.nn.ReflectionPad3d(1)(volume)
assert(reflected3:shape()[1] == 1 and reflected3:shape()[2] == 4 and reflected3:shape()[3] == 4
    and reflected3:shape()[4] == 4 and reflected3:shape()[5] == 1)
-- center matches original volume
for d = 1, 2 do for h = 1, 2 do for w = 1, 2 do
    assert(reflected3:get(1, d + 1, h + 1, w + 1, 1) == volume:get(1, d, h, w, 1))
end end end
local replicated3 = sm.nn.ReplicationPad3d(1)(volume)
assert(replicated3:get(1, 1, 1, 1, 1) == 1 and replicated3:get(1, 4, 4, 4, 1) == 8
    and replicated3:get(1, 2, 2, 2, 1) == 1 and replicated3:get(1, 3, 3, 3, 1) == 8)
local bf = sm.nn.ReflectionPad3d(1)(volume:cast("bfloat16"))
assert(bf:dtype() == "bfloat16" and bf:isfinite():all():get())
local grad = sm.grad(function(value) return sm.nn.ReplicationPad3d(1)(value):sum() end)(volume)
assert(grad:shape()[2] == 2 and grad:isfinite():all():get())
check.fails("must be smaller than input extent", function() sm.nn.ReflectionPad1d(2)(source:slice(2, 1, 2)) end)
check.fails("padding must be smaller", function() sm.nn.ReflectionPad3d(2)(volume) end)
check.fails("expects {..., time, channels} input", function() sm.nn.ReplicationPad1d(1)(sm.ones({ 2 })) end)
check.fails("expects {..., depth, height, width, channels} input", function()
    sm.nn.ReplicationPad3d(1)(sm.ones({ 2, 2, 2 }))
end)
do
    local cases = {
        { "ReflectionPad1d", sm.nn.ReflectionPad1d(1), sm.tensor({ 1, 2, 3, 4 }, { 1, 4, 1 }) },
        { "ReplicationPad1d", sm.nn.ReplicationPad1d(1), sm.tensor({ 1, 2, 3, 4 }, { 1, 4, 1 }) },
        { "CircularPad1d", sm.nn.CircularPad1d(1), sm.tensor({ 1, 2, 3, 4 }, { 1, 4, 1 }) },
        { "ReflectionPad2d", sm.nn.ReflectionPad2d(1), sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, { 1, 3, 3, 1 }) },
        { "ReplicationPad2d", sm.nn.ReplicationPad2d(1), sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, { 1, 3, 3, 1 }) },
        { "CircularPad2d", sm.nn.CircularPad2d(1), sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, { 1, 3, 3, 1 }) },
        { "ReflectionPad3d", sm.nn.ReflectionPad3d(1), sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 }) },
        { "ReplicationPad3d", sm.nn.ReplicationPad3d(1), sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 }) },
        { "CircularPad3d", sm.nn.CircularPad3d(1), sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 }) },
    }
    for _, entry in ipairs(cases) do
        local name, module, input = entry[1], entry[2], entry[3]
        local eager = module(input)
        local compiled = sm.jit(module)(input)
        assert((compiled - eager):abs():max():get() == 0, name .. " JIT parity")
        local batched = sm.stack({ input, input }, 1)
        local mapped = sm.vmap(function(sample) return module(sample) end)(batched)
        local expected_shape = { 2 }
        for _, extent in ipairs(eager:shape()) do expected_shape[#expected_shape + 1] = extent end
        assert(table.concat(mapped:shape(), "x") == table.concat(expected_shape, "x"), name .. " vmap shape")
        assert((mapped:select(1, 1) - eager):abs():max():get() == 0, name .. " vmap parity")
        local path = os.tmpname() .. ".onnx"
        sm.export_onnx(path, module, { input }, { overwrite = true })
        local serialized = assert(io.open(path, "rb")):read("*a")
        assert(#serialized > 0 and serialized:find("Concat", 1, true) ~= nil, name .. " ONNX export")
        os.remove(path)
    end
end
print("PASS 1D/3D reflection/replication padding and traceable padding modules")
