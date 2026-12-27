-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local op = require("snowmoon.ops.registry").call
local ffi = require("ffi")
local random = require("snowmoon.core.random")
local tensor = require("snowmoon.core.tensor")

local function check_padding(device)
    local plain = sm.nn.Embedding(3, 1, 1729, device)
    local padded = sm.nn.Embedding(3, 1, 1729, device, { padding_index = 0 })
    local function tokens(values, shape)
        return sm.indices(values, shape, { device = device })
    end
    sm.no_grad(function()
        padded.weight:copy_(sm.tensor({ 2, 3, 5 }, { 3, 1 }, { device = device }))
    end)
    local large, ids, seed = {}, {}, {}
    local sequence, size = { 2^24, 1, -2^24, 1 }, 384
    for i = 1, size do
        local active = i % 2 == 1
        large[i] = active and 2 or 0
        seed[i] = active and sequence[math.floor((i - 1) / 2) % 4 + 1] or 0 / 0
    end
    for i = 1, 8 do ids[i] = large[i] end
    for _, values in ipairs({ ids, large }) do
        local count = #values
        local indexed = tokens(values, { 2, count / 2 }):transpose(1, 2)
        local host_seed = {}
        for i = 1, count / 2 do
            host_seed[2 * i - 1], host_seed[2 * i] = seed[i], seed[i + count / 2]
        end
        for _ = 1, 2 do
            padded.weight:zero_grad()
            padded(indexed):backward(sm.tensor(host_seed, { count / 2, 2, 1 }, { device = device }))
            local accumulator = ffi.new("float[1]")
            for _, value in ipairs(host_seed) do if value == value then accumulator[0] = accumulator[0] + value end end
            check.tensor(padded.weight.grad:to("cpu"), { 3, 1 }, { 0, tonumber(accumulator[0]), 0 })
        end
        check.fails("class out of range", function() plain(indexed) end)
    end

    local lookup = sm.jit(function(w, indices) return op("embedding_lookup", w, indices, true) end)
    local indices = tokens({ 0, 3, 0, 2 }, { 2, 2 }):transpose(1, 2)
    check.tensor(lookup(padded.weight, indices):to("cpu"), { 2, 2, 1 }, { 0, 0, 5, 3 })
    padded.weight:zero_grad()
    padded(tokens({ 0, 0 })):sum():backward()
    check.tensor(padded.weight.grad:to("cpu"), { 3, 1 }, { 0, 0, 0 })
    for _, invalid in ipairs({ -1, 4 }) do
        check.fails("class out of range", function() padded(tokens({ 0, invalid })) end)
    end
    local mutable = tokens({ 0, 2 })
    local saved = padded(mutable):sum()
    mutable:set_(4, 2)
    check.fails("saved input 2 was modified in place", function() saved:backward() end)
    check.fails("class out of range", function() padded(mutable) end)
    check.fails("padding_index must be 0", function()
        sm.nn.Embedding(3, 1, 1729, device, { padding_index = 1 })
    end)
    print("PASS " .. device .. " embedding: zero padding, token order, index validation and saved versions")
end

local function check_collision_sums(device)
    local rows, count = 65, 16384
    local embedding = sm.nn.Embedding(rows, 1, 1729, device)
    local ids, values, expected = {}, {}, {}
    local function gradient()
        embedding.weight:zero_grad()
        local indices = sm.indices(ids, { count }, { device = device })
        local seed = sm.tensor(values, { count, 1 }, { device = device })
        embedding(indices):backward(seed)
        return embedding.weight.grad:to("cpu")
    end
    for i = 1, count do ids[i], values[i] = 2, 1 end
    for row = 1, rows do expected[row] = row == 2 and count or 0 end
    check.tensor(gradient(), { rows, 1 }, expected)

    local reference, magnitude, contributions = {}, {}, {}
    local draw, rounded = random(9137), ffi.new("float[1]")
    for row = 1, rows do reference[row], magnitude[row], contributions[row] = 0, 0, 0 end
    for i = 1, count do
        -- Row 1 cancels exactly in fp64, with the signs grouped apart.
        -- Row 2 mixes a large term and many much smaller contributions.
        local row, value
        if i <= 512 then row, value = 1, i <= 256 and 0.1 or -0.1
        elseif i <= 1024 then row, value = 2, i == 513 and 1e4 or 1e-3
        else row, value = 3 + math.floor(draw() * 62), draw() - 0.5 end
        rounded[0] = value
        values[i], ids[i] = tonumber(rounded[0]), row
        reference[row] = reference[row] + values[i]
        magnitude[row] = magnitude[row] + math.abs(values[i])
        contributions[row] = contributions[row] + 1
    end
    assert(reference[1] == 0)
    local actual, replay = gradient(), gradient()
    local function bytes(value)
        return ffi.string(tensor.state(value).buffer.data, rows * ffi.sizeof("float"))
    end
    assert(bytes(actual) == bytes(replay), device .. " embedding gradients changed bytes with identical inputs")
    for row = 1, rows do
        local scaled = contributions[row] * 2^-24
        local bound = scaled / (1 - scaled) * magnitude[row]
        local value = actual:get(row, 1)
        assert(math.abs(value - reference[row]) <= bound,
            ("%s embedding row %d: expected %.17g, got %.17g (bound %.6g)"):format(device, row, reference[row], value, bound))
    end
    print("PASS " .. device .. " embedding: exact 16384-way sum, unused rows, cancellation, mixed magnitudes and byte replay")
    return bytes(actual)
end

return function(device)
    local layer = sm.nn.Embedding(3, 2, 1729, device)
    local function tokens(values, shape)
        return sm.indices(values, shape, { device = device })
    end
    sm.no_grad(function()
        for row = 1, 3 do
            layer.weight:set_(row, row, 1):set_(10 * row, row, 2)
        end
    end)
    local result = layer(tokens({ 2, 1, 2, 3 }, { 2, 2 }):transpose(1, 2))
    check.tensor(result:to("cpu"), { 2, 2, 2 }, { 2, 20, 2, 20, 1, 10, 3, 30 })
    result:sum():backward()
    check.tensor(layer.weight.grad:to("cpu"), { 3, 2 }, { 1, 1, 2, 2, 1, 1 })
    check.tensor(layer(tokens({}, { 0 })), { 0, 2 }, {})
    check.fails("class out of range", function() layer(tokens({ 0 })) end)
    check.fails("use sm.indices", function() layer(sm.tensor({ 1 }, nil, { device = device })) end)
    local wide = { device = device, dtype = "int64" }
    local wide_ids = sm.indices({ 99LL, 2LL, 1LL }, nil, wide):slice(1, 2, 3)
    layer.weight:zero_grad()
    local wide_output = layer(wide_ids)
    check.tensor(wide_output:to("cpu"), { 2, 2 }, { 2, 20, 1, 10 })
    wide_output:sum():backward()
    check.tensor(layer.weight.grad:to("cpu"), { 3, 2 }, { 1, 1, 1, 1, 0, 0 })
    check.fails("class out of range", function() layer(sm.indices({ 4294967297LL }, nil, wide)) end)
    sm.no_grad(function() layer.weight:set_(0 / 0, 3, 1) end)
    check.tensor(layer(tokens({ 1, 2 })):to("cpu"), { 2, 2 }, { 1, 10, 2, 20 })

    local weight, ids = layer.weight, tokens({ 2, 2, 1 })
    local lookup = sm.jit(function(w, indices)
        -- Pass the trainable tensor explicitly to JIT capture.
        return op("embedding_lookup", w, indices)
    end)
    check.tensor(lookup(weight, ids):to("cpu"), { 3, 2 }, { 2, 20, 2, 20, 1, 10 })
    local gradient = sm.grad(function(w) return lookup(w, ids):sum() end)(weight)
    check.tensor(gradient:to("cpu"), { 3, 2 }, { 1, 1, 2, 2, 0, 0 })
    check.fails("class out of range", function() lookup(weight, tokens({ 1, 4, 3 })) end)
    check.tensor(lookup(weight, ids):to("cpu"), { 3, 2 }, { 2, 20, 2, 20, 1, 10 })

    local mutable = tokens({ 2 })
    local saved = layer(mutable):sum()
    mutable:set_(1, 1)
    check.fails("saved input 2 was modified in place", function() saved:backward() end)

    local repeated = sm.nn.Embedding(1, 1, 1729, device)
    local ids_repeated, coefficients = {}, {}
    local sequence = { 2^24, 1, -2^24, 1 }
    for i = 1, 2048 do
        ids_repeated[i], coefficients[i] = 1, sequence[(i - 1) % 4 + 1]
    end
    for _ = 1, 3 do
        repeated.weight:zero_grad()
        local seed = sm.tensor(coefficients, { #coefficients, 1 }, { device = device })
        local goal = (repeated(tokens(ids_repeated)) * seed):sum()
        goal:backward()
        assert(repeated.weight.grad:get(1, 1) == 1, "embedding gradients must accumulate in token order")
    end

    local width, count = 129, 128
    local small = sm.nn.Embedding(2, width, 1729, device)
    local padded_ids, values, expected = {}, {}, {}
    for i = 1, count do
        padded_ids[2 * i - 1], padded_ids[2 * i] = 0, 1
        values[i] = sequence[(i - 1) % 4 + 1]
    end
    for col = 1, width do
        expected[col], expected[width + col] = 1, 0
    end
    local strided_ids = tokens(padded_ids, { count, 2 }):select(2, 2)
    local broadcast_seed = sm.tensor(values, { count, 1 }, { device = device }):expand({ count, width })
    small(strided_ids):backward(broadcast_seed)
    check.tensor(small.weight.grad:to("cpu"), { 2, width }, expected)

    for _, rank in ipairs({ 8, 9 }) do
        local id_shape, result_shape = { 2 }, { 2 }
        for axis = 2, rank do id_shape[axis], result_shape[axis] = 1, 1 end
        result_shape[rank + 1] = 2
        local shaped_ids = tokens({ 2, 1 }, id_shape)
        layer.weight:zero_grad()
        local selected = layer(shaped_ids)
        check.tensor(selected:to("cpu"), result_shape, { 2, 20, 1, 10 })
        selected:backward(sm.tensor({ 3, 4, 5, 6 }, result_shape, { device = device }))
        check.tensor(layer.weight.grad:to("cpu"), { 3, 2 }, { 5, 6, 3, 4, 0, 0 })
    end
    check_padding(device)
    do
        local layer_bf = sm.nn.Embedding(3, 2, { seed = 1729, device = device, dtype = "bfloat16" })
        assert(layer_bf.weight:dtype() == "bfloat16")
        local ids_bf = tokens({ 1, 3, 2 })
        local output_bf = layer_bf(ids_bf)
        assert(output_bf:dtype() == "bfloat16" and output_bf:shape()[1] == 3)
        output_bf:cast("float32"):sum():backward()
        assert(layer_bf.weight.grad and layer_bf.weight.grad:dtype() == "float32")
        check.tensor(layer_bf.weight.grad:to("cpu"), { 3, 2 }, { 1, 1, 1, 1, 1, 1 }, 1e-6)
        local bag_bf = sm.nn.EmbeddingBag(3, 2, { device = device, dtype = "bfloat16", mode = "sum" })
        sm.no_grad(function() bag_bf.weight:copy_(layer_bf.weight) end)
        local bag_ids = sm.indices({ 1, 2, 3 }, nil, { device = device })
        local bag_offsets = sm.indices({ 0, 1, 3 }, nil, { device = device })
        local bag_output = bag_bf(bag_ids, bag_offsets)
        assert(bag_output:dtype() == "bfloat16")
        bag_output:cast("float32"):sum():backward()
        assert(bag_bf.weight.grad and bag_bf.weight.grad:dtype() == "float32")
        check.tensor(bag_bf.weight.grad:to("cpu"), { 3, 2 }, { 1, 1, 1, 1, 1, 1 }, 1e-6)
        check.fails("dtype must be float32 or bfloat16", function()
            sm.nn.Embedding(3, 2, { seed = 1, device = device, dtype = "int32" })
        end)
    end
    if device == "cuda" then
        sm.autocast({ activations = "bfloat16" }, function()
            local layer_auto = sm.nn.Embedding(3, 2, {
                weight = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 }, { device = device }):requires_grad_(),
            })
            local ids_auto = tokens({ 1, 2, 1 })
            local output_auto = layer_auto(ids_auto)
            assert(layer_auto.weight:dtype() == "float32", "Embedding weight should remain float32 under autocast")
            assert(output_auto:dtype() == "bfloat16", "Embedding output should honor autocast activation storage")
            output_auto:cast("float32"):sum():backward()
            assert(layer_auto.weight.grad and layer_auto.weight.grad:dtype() == "float32")
            check.tensor(layer_auto.weight.grad:to("cpu"), { 3, 2 }, { 2, 2, 1, 1, 0, 0 })

            local functional_auto_weights = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 }, { device = device })
            local functional_output = sm.nn.functional.embedding(ids_auto, functional_auto_weights)
            assert(functional_output:dtype() == "bfloat16",
                "functional embedding should honor autocast activation storage")

            local bag_auto = sm.nn.EmbeddingBag(3, 2, {
                weight = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 }, { device = device }):requires_grad_(),
                mode = "sum",
            })
            local bag_ids = sm.indices({ 1, 2, 3 }, nil, { device = device })
            local bag_offsets = sm.indices({ 0, 1, 3 }, nil, { device = device })
            local bag_output_auto = bag_auto(bag_ids, bag_offsets)
            assert(bag_output_auto:dtype() == "bfloat16",
                "EmbeddingBag output should honor autocast activation storage")
            bag_output_auto:cast("float32"):sum():backward()
            assert(bag_auto.weight.grad and bag_auto.weight.grad:dtype() == "float32")
            check.tensor(bag_auto.weight.grad:to("cpu"), { 3, 2 }, { 1, 1, 1, 1, 1, 1 })
        end)
    end
    return check_collision_sums(device)
end
