-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local bit = require("bit")
local ffi = require("ffi")
local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local prng = {}
local algorithm = "philox4x32-10"
local word_range = 4294967296ULL
local max_counter = 18446744073709551615ULL
local keys = setmetatable({}, { __mode = "k" })
local generators = setmetatable({}, { __mode = "k" })
local methods = {}
local key_mt = { __metatable = "snowmoon random key", __newindex = function()
    error("random keys are immutable", 2)
end }
local generator_mt = { __metatable = "snowmoon random generator", __index = methods }

local function words(value)
    return tonumber(ffi.cast("uint32_t", value)), tonumber(value / word_range)
end

local function unsigned(value)
    return ffi.cast("uint64_t", ffi.cast("uint32_t", value))
end

-- Philox4x32-10. Each product is computed in full before extracting its words.
function prng.block(x0, x1, x2, x3, k0, k1)
    for _ = 1, 10 do
        local lo0, hi0 = words(unsigned(x0) * 0xd2511f53ULL)
        local lo1, hi1 = words(unsigned(x2) * 0xcd9e8d57ULL)
        x0, x1, x2, x3 = bit.bxor(hi1, x1, k0), lo1, bit.bxor(hi0, x3, k1), lo0
        k0, k1 = bit.tobit(k0 + 0x9e3779b9), bit.tobit(k1 + 0xbb67ae85)
    end
    return tonumber(ffi.cast("uint32_t", x0)), x1, tonumber(ffi.cast("uint32_t", x2)), x3
end

function prng.block_at(position, low, high, attempt, domain)
    local x0, x1 = words(position)
    return prng.block(x0, x1, attempt, domain, low, high)
end

function prng.counter(low, high)
    return ffi.cast("uint64_t", high) * word_range + ffi.cast("uint64_t", low)
end

local function unsigned64(value, label)
    if ffi.istype("uint64_t", value) then return value end
    if ffi.istype("int64_t", value) and value >= 0LL then return ffi.cast("uint64_t", value) end
    assert(type(value) == "number" and value >= 0 and value < 2^53 and value % 1 == 0,
        label .. " must be an exact non-negative integer; use a ULL literal for large values")
    return ffi.cast("uint64_t", value)
end

local function new_key(low, high)
    local key = setmetatable({}, key_mt)
    keys[key] = { low = low, high = high }
    return key
end

function prng.key(seed)
    return new_key(words(unsigned64(seed, "random seed")))
end

function prng.is_key(value)
    return keys[value] ~= nil
end

function prng.key_words(value)
    local entry = assert(keys[value], "expected a random key")
    assert(not entry.symbolic, "symbolic random keys have no concrete words")
    return entry.low, entry.high
end

function prng.key_from_words(low, high)
    assert(type(low) == "number" and low >= 0 and low < 4294967296 and low % 1 == 0,
        "random key low word must be an exact uint32")
    assert(type(high) == "number" and high >= 0 and high < 4294967296 and high % 1 == 0,
        "random key high word must be an exact uint32")
    return new_key(low, high)
end

function prng.symbolic_key()
    local key = setmetatable({}, key_mt)
    keys[key] = { symbolic = true }
    return key
end

function prng.is_symbolic_key(value)
    local key = keys[value]
    return key and key.symbolic
end

function prng.is_generator(value)
    return generators[value] ~= nil
end

function prng.fold_in(key, identifier)
    local parent = assert(keys[key], "fold_in expects a random key")
    identifier = unsigned64(identifier, "random identifier")
    if parent.symbolic then
        local record, transform = capture.current()
        assert(record and transform == "sm.jit", "symbolic random key used outside sm.jit")
        local result = prng.symbolic_key()
        record("random_fold_in", result, nil, key, identifier)
        return result
    end
    local low, high = words(identifier)
    -- The third counter word separates key derivation from tensor draws.
    local a, b = prng.block(low, high, 1, 0, parent.low, parent.high)
    return new_key(a, b)
end

function prng.generator(seed)
    capture.require_eager("creating a random generator")
    replay.reject("creating a mutable random generator")
    local low, high = words(unsigned64(seed, "random seed"))
    local generator = setmetatable({}, generator_mt)
    generators[generator] = { low = low, high = high, position = 0ULL }
    return generator
end

function methods:state_dict()
    capture.require_eager("reading random generator state")
    replay.reject("reading a mutable random generator")
    local generator = assert(generators[self], "expected a random generator")
    local low, high = words(generator.position)
    return { algorithm = algorithm, version = 1, key_low = generator.low, key_high = generator.high,
        block_low = low, block_high = high }
end

local state_fields = { algorithm = true, version = true, key_low = true, key_high = true,
    block_low = true, block_high = true }

local function state_word(state, field)
    local value = rawget(state, field)
    assert(type(value) == "number" and value >= 0 and value < 2^32 and value % 1 == 0,
        "invalid random state field: " .. field)
    return value
end

function methods:prepare_load_state_dict(state)
    capture.require_eager("restoring random generator state")
    assert(generators[self], "expected a random generator")
    assert(type(state) == "table" and rawget(state, "algorithm") == algorithm and rawget(state, "version") == 1,
        "unsupported random generator state")
    for key in next, state do assert(state_fields[key], "unknown random state field: " .. tostring(key)) end
    local low, high = state_word(state, "key_low"), state_word(state, "key_high")
    local position = prng.counter(state_word(state, "block_low"), state_word(state, "block_high"))
    local restored = { low = low, high = high, position = position }
    return function()
        replay.reject("restoring a mutable random generator")
        generators[self] = restored
    end
end

function methods:load_state_dict(state)
    self:prepare_load_state_dict(state)()
    return self
end

function prng.reserve(source, blocks)
    local generator = generators[source]
    if generator then replay.reject("drawing from a mutable random generator; use a random key") end
    local stream = assert(generator or keys[source], "expected a random generator or key")
    assert(not stream.symbolic, "symbolic random key used outside sm.jit")
    local position = generator and generator.position or 0ULL
    local amount = ffi.cast("uint64_t", blocks)
    assert(position <= max_counter - amount, "random generator counter exhausted")
    return stream.low, stream.high, position, generator, position + amount
end

return prng
