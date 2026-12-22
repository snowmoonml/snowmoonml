-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local device = arg[1] or "cpu"
local options = { device = device }

local exact_input = sm.tensor({ 1, 2, 3, 4, 5 }, nil, options)
for _, bits in ipairs({ 4, 8 }) do
    local bound = 2^(bits - 1) - 1
    local weights = sm.tensor({ bound, -bound, 3, -2, 1, 0, 0, 0, 0, 0 }, { 2, 5 })
    local layer = sm.nn.quantize_linear(weights, { bits = bits, device = device })
    local first_word = bits == 4 and ((16 - bound) * 16 + 3 * 16^2 + 14 * 16^3 + 16^4 + bound)
        or ((256 - 2) * 256^3 + 3 * 256^2 + (256 - bound) * 256 + bound) - 2^32
    assert(layer.packed_weight:get(1, 1) == first_word)
    check.tensor(layer:dequantize_weight(), { 2, 5 }, weights:to_table({ flat = true }), 0)
    check.tensor(layer(exact_input), { 2 }, { 6 - bound, 0 }, 0)
    assert(#layer:parameters() == 0 and layer.scales:get(2, 1) == 0)
    assert(layer:packed_weight_bytes() == (bits == 4 and 16 or 24))
end

local rows, columns = 9, 73
local values = {}
for i = 1, rows * columns do values[i] = math.sin(i * 0.17) * (i % 7) end
local weight = sm.tensor(values, { columns, rows }, options):transpose(1, 2)
local bias = sm.full({ rows }, 0.25, options)
local options4 = { bits = 4, group_size = 15, device = device, bias = bias }
local q4 = sm.nn.quantize_linear(weight, options4)
local packed = q4:state_dict()
assert(q4:packed_weight_bytes() < weight:numel() * 4 / 4)
for _, bias_type in ipairs({ false, true }) do
    local x = sm.rand({ 2, columns, 3 }, sm.random.key(32), options):transpose(2, 3)
    local layer = bias_type and q4 or sm.nn.quantize_linear(weight, { bits = 8, device = device })
    local reference = x:matmul(layer:dequantize_weight():transpose(1, 2))
    if bias_type then reference = reference + bias end
    local actual = layer(x)
    assert(actual:dtype() == "float32" and (actual - reference):abs():max():get() < 0.00004)
    local compiled = sm.jit(layer)
    assert((compiled(x) - reference):abs():max():get() < 0.00004)
    assert(layer(sm.zeros({ 0, columns }, options)):numel() == 0)
    assert((layer(x:cast("float16")) - layer(x:cast("float16"):cast("float32"))):abs():max():get() == 0)
end

local source = sm.nn.Module(function(self, input) return self.project(input) end):register_module("project", q4)
local replacement = sm.nn.QuantizedLinear(columns, rows, { bits = 4, group_size = 15, device = device, bias = true })
local target = sm.nn.Module(function(self, input) return self.project(input) end):register_module("project", replacement)
local prefix = os.tmpname()
os.remove(prefix)
for _, filename in ipairs({ prefix, prefix .. ".safetensors" }) do
    sm.checkpoint.save_weights(filename, source)
    sm.checkpoint.load_weights(filename, target)
    os.remove(filename)
    assert((source(sm.ones({ columns }, options)) - target(sm.ones({ columns }, options))):abs():max():get() == 0)
end

local previous = replacement.packed_weight:get(1, 1)
local invalid = source:state_dict()
invalid["project.packed_weight"]:set_(0, 1, 1)
invalid["project.format"]:set_(8, 2)
check.fails("incompatible quantized Linear format", function() target:load_state_dict(invalid) end)
assert(replacement.packed_weight:get(1, 1) == previous)
invalid["project.format"]:set_(4, 2)
invalid["project.scales"]:set_(math.huge, 1, 1)
check.fails("scales must be finite", function() target:load_state_dict(invalid) end)
assert(replacement.packed_weight:get(1, 1) == previous)

check.fails("QuantizedLinear is for inference", function()
    return q4(sm.ones({ columns }, options):requires_grad_())
end)
check.fails("input features do not match", function() return q4(exact_input) end)
check.fails("weights must be finite", function()
    sm.nn.quantize_linear(sm.full({ 1, 1 }, 0 / 0), { bits = 4 })
end)
assert(packed.format:get(2) == 4 and packed.format:get(5) == 15)

print("PASS " .. device .. " INT8 and INT4 packing, strided inference, JIT, and atomic checkpoint validation")
