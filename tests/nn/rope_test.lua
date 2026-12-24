-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local rope, tables = sm.nn.rope, sm.nn.rope_tables

return function(device)
    local function input(values, shape)
        return sm.tensor(values, shape, { device = device })
    end
    local function positions(values, shape, dtype)
        return sm.indices(values, shape, { device = device, dtype = dtype or "int64" })
    end
    local function close(actual, expected)
        local shape = expected:shape()
        for axis, extent in ipairs(actual:shape()) do assert(shape[axis] == extent) end
        local values, reference = actual:to_table({ flat = true }), expected:to_table({ flat = true })
        assert(#values == #reference)
        for i, value in ipairs(values) do assert(math.abs(value - reference[i]) < 2e-6) end
    end

    local shape = { 1, 1, 1, 5 }
    local head = input({ 1, 2, 3, 4, 5 }, shape)
    local quarter_turn = input({ 0, 0, 1, 1 }, { 1, 4 })
    check.tensor(rope(head, { tables = quarter_turn }), shape, { -3, -4, 1, 2, 5 })
    check.tensor(rope(head, { tables = quarter_turn, layout = "interleaved" }), shape, { -2, 1, -4, 3, 5 })
    local two = input({ 1, 2 }, { 1, 1, 1, 2 })
    check.tensor(rope(two), two:shape(), { 1, 2 })
    local c, s = math.cos(1), math.sin(1)
    check.tensor(rope(two, { position_offset = 1 }), two:shape(), { c - 2*s, s + 2*c }, 2e-6)
    check.tensor(rope(two, { position_offset = -1 }), two:shape(), { c + 2*s, -s + 2*c }, 2e-6)
    local phases = tables(1, { dims = 4, base = 4, position_offset = 2, device = device })
    check.tensor(phases, { 1, 4 }, { math.cos(2), c, math.sin(2), s }, 2e-6)
    local distant = tables(1, { dims = 8, position_offset = 4097, device = device })
    local phase = 4097 * 10000^(-0.25)
    assert(math.abs(distant:get(1, 2) - math.cos(phase)) < 4e-8)
    assert(math.abs(distant:get(1, 6) - math.sin(phase)) < 4e-8)

    local sequence = input({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, { 1, 1, 3, 4 })
    local cached = tables(3, { dims = 4, position_offset = 2048, device = device })
    local full = rope(sequence, { position_offset = 2048 })
    close(full, rope(sequence, { tables = cached }))
    local first = rope(sequence:slice(3, 1, 1), { tables = cached:slice(1, 1, 1) })
    local rest = rope(sequence:slice(3, 2, 3), { position_offset = 2049 })
    close(full, sm.concat({ first, rest }, 3))
    local wide = rope(sequence:cast("bfloat16"), { tables = cached })
    assert(wide:dtype() == "bfloat16")
    close(wide:cast("float32"), full:cast("bfloat16"):cast("float32"))

    -- A transposed position view with resets and different positions per example.
    local ids = positions({ 2, 0, 0, 1, 2, 0 }, { 3, 2 }, "int32"):transpose(1, 2)
    local batch = sequence:expand({ 2, 2, 3, 4 })
    local batched = rope(batch, { positions = ids, layout = "interleaved" })
    close(batched, rope(batch, { tables = tables(ids, { dims = 4 }), layout = "interleaved" }))
    local repeated = positions({ 2, 0, 2 }, { 3 })
    close(batched:slice(1, 1, 1), rope(sequence:expand({ 1, 2, 3, 4 }), {
        positions = repeated, layout = "interleaved",
    }))
    local reset = batched:get(1, 2, 2, 3)
    assert(reset == sequence:get(1, 1, 2, 3) and batched:get(1, 1, 1, 1) ~= sequence:get(1, 1, 1, 1))
    local compiled = sm.jit(function(x, p) return rope(x, { positions = p }) end)
    close(compiled(batch, ids), rope(batch, { positions = ids }))
    local other = positions({ 0, 0, 0, 0, 0, 0 }, { 3, 2 }, "int32"):transpose(1, 2)
    close(compiled(batch, other), batch)
    local compiled_offset = sm.jit(function(x) return rope(x, { position_offset = 2048 }) end)
    close(compiled_offset(sequence), full)

    local weighted = input({ 2, 3, 5, 7, 11 }, shape)
    for _, layout in ipairs({ "half_split", "interleaved" }) do
        local apply = function(x) return rope(x, { dims = 4, position_offset = 2, layout = layout }) end
        check.gradient(apply, { head })
        local grad = sm.grad(function(x) return (rope(x, { tables = quarter_turn, layout = layout }) * weighted):sum() end)(head)
        local expected = layout == "half_split" and { 5, 7, -2, -3, 11 } or { 3, -2, 7, -5, 11 }
        check.tensor(grad, shape, expected)
    end
    do
        local weighted_sequence = input({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, { 1, 1, 3, 4 })
        for _, layout in ipairs({ "half_split", "interleaved" }) do
            local full_tables = tables(3, { dims = 4, position_offset = 2048, device = device })
            local fused = rope(sequence, { tables = full_tables, layout = layout })
            local composed = rope(sequence, { position_offset = 2048, layout = layout })
            close(fused, composed)
            local fused_grad = sm.grad(function(x)
                return (rope(x, { tables = full_tables, layout = layout }) * weighted_sequence):sum()
            end)(sequence)
            local composed_grad = sm.grad(function(x)
                return (rope(x, { position_offset = 2048, layout = layout }) * weighted_sequence):sum()
            end)(sequence)
            close(fused_grad, composed_grad)
            local shifted_input = sequence:slice(3, 2, 3)
            local shifted_tables = tables(3, { dims = 4, position_offset = 2048, device = device }):slice(1, 2, 3)
            close(rope(shifted_input, { tables = shifted_tables, layout = layout }),
                rope(shifted_input, { position_offset = 2049, layout = layout }))
        end
    end
    check.tensor(rope(sm.zeros({ 1, 1, 0, 4 }, { device = device })), { 1, 1, 0, 4 }, {})

    check.fails("positive even integer", function() rope(head) end)
    check.fails("fit the input head width", function() rope(head, { dims = 6 }) end)
    check.fails("rope layout", function() rope(two, { layout = false }) end)
    check.fails("rope base", function() rope(two, { base = math.huge }) end)
    check.fails("exact Lua integers", function() rope(two, { position_offset = 0.5 }) end)
    check.fails("mutually exclusive", function() rope(sequence, { positions = repeated, position_offset = 0 }) end)
    check.fails("int32 or int64", function() rope(sequence, { positions = sequence:select(1, 1) }) end)
    check.fails("must match the input batch", function() rope(sequence, { positions = ids }) end)
    check.fails("already encode base and positions", function() rope(sequence, { tables = cached, base = 4 }) end)
    check.fails("must match the batch, time and rotary dimensions", function() rope(two, { tables = cached, dims = 2 }) end)
    print("PASS " .. device .. " RoPE layouts, tables, offsets, explicit positions, BF16, JIT, and gradients")
end
