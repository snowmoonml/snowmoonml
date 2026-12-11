local sm = require("snowmoon")
local check = require("tests.check")
local op = require("snowmoon.ops.registry").call

return function(device)
    local layer = sm.nn.Embedding(3, 2, 1729, device)
    local function tokens(values, shape)
        return sm.tensor(values, shape, { device = device })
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
    check.fails("class out of range", function() layer(tokens({ 1.5 })) end)
    check.fails("class out of range", function() layer(tokens({ 0 / 0 })) end)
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
    check.fails("class out of range", function() lookup(weight, tokens({ 1, math.huge, 3 })) end)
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
        local goal = (repeated(tokens(ids_repeated)) * tokens(coefficients, { #coefficients, 1 })):sum()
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
    local broadcast_seed = tokens(values, { count, 1 }):expand({ count, width })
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
        selected:backward(tokens({ 3, 4, 5, 6 }, result_shape))
        check.tensor(layer.weight.grad:to("cpu"), { 3, 2 }, { 5, 6, 3, 4, 0, 0 })
    end
end
