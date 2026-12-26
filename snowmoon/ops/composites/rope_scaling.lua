-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")

local rope_scaling = {}

local allowed = {
    default = { type = true, rope_type = true },
    linear = { type = true, rope_type = true, factor = true },
    yarn = {
        type = true, rope_type = true, factor = true, original_max_position_embeddings = true,
        attention_factor = true, beta_fast = true, beta_slow = true, truncate = true,
        mscale = true, mscale_all_dim = true,
    },
}

local function finite(value, label)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        label .. " must be a finite number")
    local narrowed = dtype.scalar(value)
    assert(narrowed == narrowed and math.abs(narrowed) < math.huge,
        label .. " must be finite in float32")
    return value
end

local function positive(value, label, minimum, inclusive)
    finite(value, label)
    if inclusive then
        assert(value >= minimum, label .. " must be finite and at least " .. tostring(minimum))
    else
        assert(value > minimum, label .. " must be finite and greater than " .. tostring(minimum))
    end
    return value
end

local function exact_integer(value, label)
    assert(type(value) == "number" and value >= 1 and value < 2^53 and value % 1 == 0,
        label .. " must be a positive exact integer")
    return value
end

local function yarn_attention(factor, attention_factor, mscale, mscale_all_dim)
    if attention_factor ~= nil then return positive(attention_factor, "rope_scaling attention_factor", 0, false) end
    local function get_mscale(scale, multiplier)
        if scale <= 1 then return 1.0 end
        return 0.1 * (multiplier or 1) * math.log(scale) + 1.0
    end
    if mscale and mscale ~= 0 and mscale_all_dim and mscale_all_dim ~= 0 then
        return get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim)
    end
    return get_mscale(factor, 1)
end

function rope_scaling.normalize(value, label, max_positions)
    label = label or "rope_scaling"
    if value == nil then return nil end
    assert(type(value) == "table", label .. " must be an object")
    local kind = value.type
    if value.rope_type ~= nil then
        if kind ~= nil then
            assert(kind == value.rope_type, label .. " type and rope_type must match")
        end
        kind = value.rope_type
    end
    assert(type(kind) == "string", label .. " must specify a string type")
    local fields = allowed[kind]
    assert(fields, label .. " type is unsupported: " .. kind)
    for key in pairs(value) do
        assert(fields[key], "unknown " .. label .. " field: " .. tostring(key))
    end
    if kind == "default" then return nil end
    local factor = positive(value.factor, label .. " factor", 1, true)
    if kind == "linear" then return { type = "linear", factor = factor } end
    local original = value.original_max_position_embeddings
    if original == nil then
        assert(max_positions ~= nil, label .. " original_max_position_embeddings is required for yarn")
        original = max_positions
    end
    original = exact_integer(original, label .. " original_max_position_embeddings")
    local attention_factor = value.attention_factor
    if attention_factor ~= nil then
        positive(attention_factor, label .. " attention_factor", 0, false)
    end
    local beta_fast = value.beta_fast
    if beta_fast == nil then beta_fast = 32 else positive(beta_fast, label .. " beta_fast", 0, false) end
    local beta_slow = value.beta_slow
    if beta_slow == nil then beta_slow = 1 else positive(beta_slow, label .. " beta_slow", 0, false) end
    assert(beta_fast >= beta_slow, label .. " beta_fast must be at least beta_slow")
    local truncate = value.truncate
    if truncate == nil then truncate = true end
    assert(type(truncate) == "boolean", label .. " truncate must be a boolean")
    local mscale, mscale_all_dim = value.mscale, value.mscale_all_dim
    if mscale ~= nil then positive(mscale, label .. " mscale", 0, true) end
    if mscale_all_dim ~= nil then positive(mscale_all_dim, label .. " mscale_all_dim", 0, true) end
    return {
        type = "yarn", factor = factor,
        original_max_position_embeddings = original,
        attention_factor = yarn_attention(factor, attention_factor, mscale, mscale_all_dim),
        beta_fast = beta_fast, beta_slow = beta_slow, truncate = truncate,
        mscale = mscale, mscale_all_dim = mscale_all_dim,
    }
end

function rope_scaling.yarn_range(config, base, width)
    assert(type(base) == "number" and base > 1 and base < math.huge,
        "rope_scaling yarn requires base greater than 1")
    local log_base = math.log(base)
    local function correction_dim(rotations)
        return (width * math.log(config.original_max_position_embeddings / (rotations * 2 * math.pi)))
            / (2 * log_base)
    end
    local low = correction_dim(config.beta_fast)
    local high = correction_dim(config.beta_slow)
    if config.truncate then
        low, high = math.floor(low), math.ceil(high)
    end
    return math.max(low, 0), math.min(high, width - 1)
end

return rope_scaling
