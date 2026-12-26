-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local attention = sm.nn.scaled_dot_product_attention

return function(device)
    local function input(values, shape)
        return sm.tensor(values, shape, { device = device })
    end
    local function close(left, right)
        assert((left - right):abs():max():get() < 3e-6, "attention outputs or gradients differ")
    end
    local q = input({ 0, 0 }, { 1, 1, 2, 1 })
    local k = sm.zeros({ 1, 1, 8, 1 }, { device = device })
    local v = input({ 1, 3, 5, 7, 9, 100, 200, 400 }, { 1, 1, 8, 1 })
    local pad = input({ 0, 0, 0, 0, 0, 1, 1, 1 }, { 1, 8 })
    local dims = { 1, 1, 2, 1 }
    check.tensor(attention(q, k, v, { attention_mask = pad }), dims, { 5, 5 }, 1e-6)
    check.tensor(attention(q, k, v, { causal = true, query_offset = 0 }), dims, { 1, 2 }, 1e-6)
    check.tensor(attention(q, k, v, { causal = true, query_offset = 3, attention_mask = pad }), dims, { 4, 5 }, 1e-6)
    check.tensor(attention(q, k, v, { causal = true, query_offset = 6, attention_mask = pad }), dims, { 5, 5 }, 1e-6)
    check.tensor(attention(q, k, v, { causal = true, query_offset = -1 }), dims, { 0, 1 }, 1e-6)
    check.fails("different query and key lengths requires query_offset", function()
        attention(q, k, v, { causal = true })
    end)
    check.fails("query_offset requires causal=true and an exact integer", function()
        attention(q, k, v, { query_offset = 0 })
    end)
    check.fails("query_offset requires causal=true and an exact integer", function()
        attention(q, k, v, { causal = true, query_offset = 1.5 })
    end)
    check.fails("attention_mask must broadcast", function()
        attention(q, k, v, { attention_mask = pad:transpose(1, 2) })
    end)
    check.fails("attention dropout seed", function() attention(q, k, v, { dropout = 0.3 }) end)
    check.fails("unknown scaled_dot_product_attention option", function() attention(q, k, v, { window = 2 }) end)
    check.fails("query heads must be a multiple", function()
        attention(q:expand({ 1, 3, 2, 1 }), k:expand({ 1, 2, 8, 1 }), v:expand({ 1, 2, 8, 1 }))
    end)
    local compiled = sm.jit(function(a, b, c)
        return attention(a, b, c, { causal = true, query_offset = 3 })
    end)
    close(compiled(q, k, v), attention(q, k, v, { causal = true, query_offset = 3 }))

    local sequence = input({ 0.1, 0.3, 0, 1, -0.8, 0.2, 0.9, 0.6, -0.7, -0.2 }, { 1, 1, 5, 2 })
    local keys = sequence:slice(3, 1, 5):transpose(3, 4):to(device):transpose(3, 4)
    local values = input({ 1, 3, 4, 2, 5 }, { 1, 1, 5, 1 })
    local full = attention(sequence, keys, values, { causal = true })
    local prefix = attention(sequence:slice(3, 1, 2), keys:slice(3, 1, 2), values:slice(3, 1, 2), { causal = true })
    local suffix = attention(sequence:slice(3, 3, 5), keys, values, { causal = true, query_offset = 2 })
    close(sm.concat({ prefix, suffix }, 3), full)
    close(attention(sequence, keys, values, { dropout = 0 }), attention(sequence, keys, values))
    local seeded = { causal = true, dropout = 0.4, seed = 73 }
    close(attention(sequence, keys, values, seeded), attention(sequence, keys, values, seeded))
    local wide = attention(sequence:cast("bfloat16"), keys:cast("bfloat16"), values:cast("bfloat16"), { causal = true })
    assert(wide:dtype() == "float32" and (wide - full):abs():max():get() < 0.008)
    do
        local q64 = sequence:cast("float64"):requires_grad_()
        local k64 = keys:cast("float64"):requires_grad_()
        local v64 = values:cast("float64"):requires_grad_()
        local out64 = attention(q64, k64, v64, { causal = true, scale = 0.7 })
        assert(out64:dtype() == "float64")
        local expected64 = attention(sequence:cast("float64"), keys:cast("float64"),
            values:cast("float64"), { causal = true, scale = 0.7 })
        assert((out64 - expected64):abs():max():get() <= 1e-12)
        local mask_values = {}
        for row = 1, 5 do
            for column = 1, 5 do mask_values[#mask_values + 1] = column <= row and 0 or 1 end
        end
        local mask64 = sm.tensor(mask_values, { 1, 1, 5, 5 }, { device = device, dtype = "float64" })
        local masked64 = attention(q64, k64, v64, { causal = true, attention_mask = mask64 })
        assert(masked64:dtype() == "float64" and masked64:cast("float32"):isfinite():all():get())
        out64:sum():backward()
        assert(q64.grad and q64.grad:dtype() == "float64"
            and q64.grad:cast("float32"):isfinite():all():get())
        assert(k64.grad and k64.grad:dtype() == "float64" and v64.grad and v64.grad:dtype() == "float64")
        local compiled64 = sm.jit(function(a, b, c)
            return attention(a, b, c, { causal = true, scale = 0.7 })
        end)
        local jit64 = compiled64(sequence:cast("float64"), keys:cast("float64"), values:cast("float64"))
        assert(jit64:dtype() == "float64" and (jit64 - expected64):abs():max():get() <= 1e-12)
        check.fails("must be an FP64 tensor", function()
            attention(q64, k64, v64, { attention_mask = sm.zeros({ 1, 1, 5, 5 }, { device = device }) })
        end)
    end
    do
        local q = input({ 0.2, -0.4, 0.7, 0.1, -0.3, 0.5, 0.6, -0.8 }, { 1, 2, 2, 2 }):requires_grad_()
        local k = input({ 0.3, 0.1, -0.6, 0.4, 0.8, -0.2, 0.5, -0.7 }, { 1, 2, 2, 2 }):requires_grad_()
        local v = input({ 0.5, -0.1, 0.2, 0.9, -0.3, 0.7, 0.4, -0.6 }, { 1, 2, 2, 2 }):requires_grad_()
        local fast = attention(q, k, v, { causal = true, scale = 1 })
        local generic = attention(q, k, v, {
            causal = true, scale = 1,
            attention_mask = input({ 0, 0, 0, 0 }, { 2, 2 }),
        })
        close(fast, generic)
        fast:sum():backward()
        local q_grad, k_grad, v_grad = q.grad:clone(), k.grad:clone(), v.grad:clone()
        q:zero_grad(); k:zero_grad(); v:zero_grad()
        generic:sum():backward()
        close(q.grad, q_grad); close(k.grad, k_grad); close(v.grad, v_grad)
        q:zero_grad(); k:zero_grad(); v:zero_grad()
        for _, scale in ipairs({ 0, 0.5, -1.25 }) do
            local fast_scaled = attention(q, k, v, { causal = true, scale = scale })
            local generic_scaled = attention(q, k, v, {
                causal = true, scale = scale,
                attention_mask = input({ 0, 0, 0, 0 }, { 2, 2 }),
            })
            close(fast_scaled, generic_scaled)
            fast_scaled:sum():backward()
            local scaled_q_grad, scaled_k_grad, scaled_v_grad = q.grad:clone(), k.grad:clone(), v.grad:clone()
            q:zero_grad(); k:zero_grad(); v:zero_grad()
            generic_scaled:sum():backward()
            close(q.grad, scaled_q_grad); close(k.grad, scaled_k_grad); close(v.grad, scaled_v_grad)
            q:zero_grad(); k:zero_grad(); v:zero_grad()
        end
    end
    do
        local q = input({ 0.2, -0.4, 0.7, 0.1 }, { 1, 2, 1, 2 }):requires_grad_()
        local k = input({ 0.3, 0.1, -0.6, 0.4, 0.8, -0.2, 0.5, -0.7, 0.2, 0.6, -0.1, 0.9 }, { 1, 2, 3, 2 }):requires_grad_()
        local v = input({ 0.5, -0.1, 0.2, 0.9, -0.3, 0.7, 0.4, -0.6, 0.8, 0.2, -0.5, 0.3 }, { 1, 2, 3, 2 }):requires_grad_()
        local mask = input({ 0, 0, 0 }, { 1, 3 })
        for _, scale in ipairs({ false, 1, 0.5 }) do
            local options = { causal = true, query_offset = 2 }
            local generic_options = { causal = true, query_offset = 2, attention_mask = mask }
            if scale then options.scale, generic_options.scale = scale, scale end
            local fast = attention(q, k, v, options)
            local generic = attention(q, k, v, generic_options)
            close(fast, generic)
            fast:sum():backward()
            local q_grad, k_grad, v_grad = q.grad:clone(), k.grad:clone(), v.grad:clone()
            q:zero_grad(); k:zero_grad(); v:zero_grad()
            generic:sum():backward()
            close(q.grad, q_grad); close(k.grad, k_grad); close(v.grad, v_grad)
            q:zero_grad(); k:zero_grad(); v:zero_grad()
        end
    end

    local one = input({ 2 }, { 1, 1, 1, 1 }):requires_grad_()
    local two = input({ -1, 3 }, { 1, 1, 2, 1 }):requires_grad_()
    local pair = input({ 4, 8 }, { 1, 1, 2, 1 }):requires_grad_()
    local hidden = input({ 1, 1 }, { 1, 2 })
    local blocked = attention(one, two, pair, { attention_mask = hidden })
    check.tensor(blocked, { 1, 1, 1, 1 }, { 0 })
    blocked:sum():backward()
    check.tensor(one.grad, one:shape(), { 0 })
    check.tensor(two.grad, two:shape(), { 0, 0 })
    check.tensor(pair.grad, pair:shape(), { 0, 0 })
    local bias = input({ -math.huge, -math.huge }, { 1, 2 }):requires_grad_()
    local absent = attention(one, two, pair, { bias = bias })
    check.tensor(absent, { 1, 1, 1, 1 }, { 0 })
    absent:sum():backward()
    check.tensor(bias.grad, bias:shape(), { 0, 0 })
    local shifted = input({ 0, math.log(3) }, { 1, 2 })
    check.tensor(attention(one, two, pair, { scale = 0, bias = shifted }), { 1, 1, 1, 1 }, { 7 }, 1e-6)

    local gq = input({ 0.1, 0.6, -0.4, 0.3, 0.8, -0.1, 0.7, -0.6 }, { 1, 4, 2, 1 })
    local gk = input({ -0.2, 0.5, -1, 0.1 }, { 1, 2, 2, 1 }):transpose(2, 3)
    local gv = input({ 0.3, -0.5, -0.4, 0.8 }, { 1, 2, 2, 1 }):transpose(2, 3)
    local gb = input({ 0, 0.1, 0.2, -0.2 }, { 2, 2 })
    local function grouped(a, b, c, d)
        return attention(a, b, c, { bias = d })
    end
    local function repeated(value)
        local first, second = value:select(2, 1), value:select(2, 2)
        return sm.stack({ first, first, second, second }, 2)
    end
    local function expanded(a, b, c, d)
        return attention(a, repeated(b), repeated(c), { bias = d })
    end
    close(grouped(gq, gk, gv, gb), expanded(gq, gk, gv, gb))
    local actual = { sm.grad(function(...) return grouped(...):sum() end)(gq, gk, gv, gb) }
    local expected = { sm.grad(function(...) return expanded(...):sum() end)(gq, gk, gv, gb) }
    for i = 1, #actual do close(actual[i], expected[i]) end
    check.gradient(grouped, { gq, gk, gv, gb })
    print("PASS " .. device .. " scaled dot-product attention defaults, offsets, padded cache, GQA, and gradients")
end
