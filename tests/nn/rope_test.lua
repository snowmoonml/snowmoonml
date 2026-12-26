-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local scaling_fixture = require("tests.fixtures.rope_scaling")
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
    local scaled_direct = rope(two, { position_offset = 2, scaling_factor = 2 })
    close(scaled_direct, rope(two, { position_offset = 1 }))
    local scaled_tables = tables(3, { dims = 4, base = 10000, scaling_factor = 2, device = device })
    local unscaled_tables = tables(2, { dims = 4, base = 10000, device = device })
    assert(math.abs(scaled_tables:get(1, 1) - unscaled_tables:get(1, 1)) < 1e-7)
    for column = 1, 4 do
        assert(math.abs(scaled_tables:get(3, column) - unscaled_tables:get(2, column)) < 1e-6)
    end
    check.fails("scaling_factor must be positive", function() rope(two, { scaling_factor = 0 }) end)
    check.fails("already encode base and positions", function() rope(sequence, { tables = cached, scaling_factor = 2 }) end)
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

    do
        local fixture = scaling_fixture
        for _, case in ipairs(fixture.cases) do
            local positions = positions(case.positions, { #case.positions }, "int32")
            local options = { dims = case.width, base = case.base, device = device }
            if case.scaling ~= nil then options.scaling = case.scaling end
            local actual = tables(positions, options)
            local actual_shape = actual:shape()
            assert(#actual_shape == 2 and actual_shape[1] == #case.positions and actual_shape[2] == case.width,
                "scaling fixture shape " .. case.name)
            for row = 1, #case.positions do
                for column = 1, case.width do
                    local expected = case.expected[row][column]
                    local value = actual:get(row, column)
                    local delta = math.abs(value - expected)
                    assert(delta <= case.tolerance,
                        ("rope scaling fixture %s row %d col %d: expected %.9g got %.9g"):format(
                            case.name, row, column, expected, value))
                end
            end
        end

        local yarn = { type = "yarn", factor = 2, original_max_position_embeddings = 16 }
        local yarn_positions = positions({ 0, 1, 7, 16 }, { 4 }, "int64")
        local direct_tables = tables(yarn_positions, { dims = 8, base = 10000, scaling = yarn, device = device })
        local from_scaling = tables(yarn_positions,
            { dims = 8, base = 10000, scaling = yarn, device = device })
        close(from_scaling, direct_tables)
        local linear_tables = tables(yarn_positions, { dims = 8, base = 10000, scaling_factor = 2, device = device })
        local linear_config = tables(yarn_positions,
            { dims = 8, base = 10000, scaling = { type = "linear", factor = 2 }, device = device })
        close(linear_tables, linear_config)
        local default_alias = tables(yarn_positions,
            { dims = 8, base = 10000, scaling = { rope_type = "default" }, device = device })
        close(default_alias, tables(yarn_positions, { dims = 8, base = 10000, device = device }))
        local yarn_alias = tables(yarn_positions,
            { dims = 8, base = 10000, scaling = { rope_type = "yarn", factor = 2,
                original_max_position_embeddings = 16 }, device = device })
        close(yarn_alias, from_scaling)

        local scaled_input = input({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24 }, { 1, 1, 3, 8 })
        local scaled_by_tables = rope(scaled_input, { tables = direct_tables:slice(1, 1, 3) })
        local scaled_direct = rope(scaled_input, { positions = positions({ 0, 1, 7 }, { 3 }, "int64"),
            dims = 8, base = 10000, scaling = yarn })
        close(scaled_direct, scaled_by_tables)
        local scaled_grad = sm.grad(function(value)
            return (rope(value, { positions = positions({ 0, 1, 7 }, { 3 }, "int64"),
                dims = 8, base = 10000, scaling = yarn }) * scaled_input):sum()
        end)(scaled_input)
        local table_grad = sm.grad(function(value)
            return (rope(value, { tables = direct_tables:slice(1, 1, 3) }) * scaled_input):sum()
        end)(scaled_input)
        close(scaled_grad, table_grad)
        local compiled_scaling = sm.jit(function(value, position)
            return rope(value, { positions = position, dims = 8, base = 10000, scaling = yarn })
        end)
        local jit_positions = positions({ 2, 3, 16 }, { 3 }, "int64")
        close(compiled_scaling(scaled_input, jit_positions),
            rope(scaled_input, { positions = jit_positions, dims = 8, base = 10000, scaling = yarn }))

        check.fails("scaling and scaling_factor are mutually exclusive", function()
            tables(yarn_positions, { dims = 8, scaling_factor = 2, scaling = yarn })
        end)
        check.fails("rope scaling must be an object", function()
            tables(yarn_positions, { dims = 8, scaling = "yarn" })
        end)
        check.fails("type is unsupported", function()
            tables(yarn_positions, { dims = 8, scaling = { type = "dynamic", factor = 2 } })
        end)
        check.fails("type and rope_type must match", function()
            tables(yarn_positions, { dims = 8, scaling = { type = "yarn", rope_type = "linear", factor = 2 } })
        end)
        check.fails("original_max_position_embeddings is required", function()
            tables(yarn_positions, { dims = 8, scaling = { type = "yarn", factor = 2 } })
        end)
        check.fails("factor must be finite and at least 1", function()
            tables(yarn_positions, { dims = 8, scaling = { type = "yarn", factor = 0.5,
                original_max_position_embeddings = 16 } })
        end)
        check.fails("beta_fast must be at least beta_slow", function()
            tables(yarn_positions, { dims = 8, scaling = { type = "yarn", factor = 2,
                original_max_position_embeddings = 16, beta_fast = 2, beta_slow = 4 } })
        end)
        check.fails("attention_factor must be finite and greater than 0", function()
            tables(yarn_positions, { dims = 8, scaling = { type = "yarn", factor = 2,
                original_max_position_embeddings = 16, attention_factor = 0 } })
        end)
        check.fails("base greater than 1", function()
            tables(yarn_positions, { dims = 8, base = 1, scaling = { type = "yarn", factor = 2,
                original_max_position_embeddings = 16 } })
        end)
        check.fails("already encode base and positions", function()
            rope(scaled_input, { tables = direct_tables:slice(1, 1, 3), scaling = yarn })
        end)
    end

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
    do
        local generator = sm.random.generator(43)
        local point = sm.randn({ 1, 2, 3, 4 }, generator, { device = device })
        local direction = sm.randn({ 1, 2, 3, 4 }, generator, { device = device })
        local weights = sm.randn({ 1, 2, 3, 4 }, generator, { device = device })
        local cached_tables = tables(3, { dims = 4, device = device })
        local function loss(value)
            return (rope(value, { tables = cached_tables }) * weights):sum()
        end
        local _, tangent = sm.jvp(loss, { point }, { direction })
        local eps = 1e-3
        local plus = sm.no_grad(function() return loss(point + direction * eps):get() end)
        local minus = sm.no_grad(function() return loss(point - direction * eps):get() end)
        local numeric = (plus - minus) / (2 * eps)
        assert(math.abs(tangent:get() - numeric) <= 2e-3 * math.max(1, math.abs(numeric)))
        local first = sm.grad(loss)
        local reverse = sm.grad(function(value)
            return (first(value) * direction):sum()
        end)(point)
        local _, mixed = sm.jvp(first, { point }, { direction })
        assert((reverse - mixed):abs():max():get() <= 1e-5)
    end
    if device == "cuda" then
        local registry = require("snowmoon.ops.registry")
        local generator = sm.random.generator(47)
        local point = sm.randn({ 1, 2, 3, 4 }, generator, { device = device })
        local direction = sm.randn({ 1, 2, 3, 4 }, generator, { device = device })
        local weights = sm.randn({ 1, 2, 3, 4 }, generator, { device = device })
        local cached_tables = tables(3, { dims = 4, device = device })
        for _, mode in ipairs({ 0, 1 }) do
            local function direct_loss(value)
                return (registry.call("rope_apply_cuda", value, cached_tables, 4, mode) * weights):sum()
            end
            local _, tangent = sm.jvp(direct_loss, { point }, { direction })
            local eps = 1e-3
            local plus = sm.no_grad(function() return direct_loss(point + direction * eps):get() end)
            local minus = sm.no_grad(function() return direct_loss(point - direction * eps):get() end)
            local numeric = (plus - minus) / (2 * eps)
            assert(math.abs(tangent:get() - numeric) <= 2e-3 * math.max(1, math.abs(numeric)))
            local first = sm.grad(direct_loss)
            local reverse = sm.grad(function(value)
                return (first(value) * direction):sum()
            end)(point)
            local _, mixed = sm.jvp(first, { point }, { direction })
            assert((reverse - mixed):abs():max():get() <= 1e-5)
        end
    end
    print("PASS " .. device .. " RoPE layouts, tables, offsets, explicit positions, BF16, JIT, scaling, and gradients")
end
