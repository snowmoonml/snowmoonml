-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local prng = require("snowmoon.core.prng")
local check = require("tests.check")

local device = arg[1] or "cpu"
if device == "cuda" then assert(sm.cuda.is_available(), "CUDA is required for the CUDA random tests") end
local options = { device = device }

local function bits(value)
    local host = value:to("cpu"):reshape({ value:numel() })
    local word = ffi.new("float[1]")
    local hex = {}
    for index = 1, host:numel() do
        word[0] = host:get(index)
        hex[index] = (ffi.string(word, 4):gsub(".", function(byte) return ("%02x"):format(byte:byte()) end))
    end
    return table.concat(hex)
end

-- Shell driver runs each half of the restore test with a new LuaJIT process.
if arg[2] then
    local rng = sm.random.generator(18446744073709551557ULL)
    local function prefix()
        sm.rand({ 3, 17 }, rng, options)
        sm.randn({ 7 }, rng, options)
        sm.randint(-10, 14, { 7 }, rng, options)
        sm.nn.Dropout(0.25, { generator = rng })(sm.ones({ 3, 19 }, options))
    end
    if arg[2] == "save" then
        prefix()
        local state = rng:state_dict()
        print(string.format("%s %d %.0f %.0f %.0f %.0f", state.algorithm, state.version,
            state.key_low, state.key_high, state.block_low, state.block_high))
        return
    elseif arg[2] == "resume" then
        local algorithm, version, key_low, key_high, block_low, block_high =
            arg[3]:match("^(%S+) (%d+) (%d+) (%d+) (%d+) (%d+)$")
        rng:load_state_dict({ algorithm = algorithm, version = tonumber(version), key_low = tonumber(key_low),
            key_high = tonumber(key_high), block_low = tonumber(block_low), block_high = tonumber(block_high) })
    else
        assert(arg[2] == "full", "unknown random resume test mode")
        prefix()
    end
    print(bits(sm.randn({ 3, 65 }, rng, options)) .. bits(sm.rand({ 257 }, rng, options)))
    local probabilities = sm.full({ 17 }, 0.25, options)
    print(bits(sm.bernoulli(probabilities, rng):cast("float32")))
    local categories = sm.categorical(sm.tensor({ 1, 3, 6 }, nil, options), rng, { samples = 17 })
    for _, category in ipairs(categories:to_table({ flat = true })) do print(tostring(category)) end
    local integers = sm.randint(-9007199254740993LL, 9007199254740993LL, { 17 }, rng, options)
    for _, integer in ipairs(integers:to_table({ flat = true })) do print(tostring(integer)) end
    local dropout = sm.nn.Dropout(0.25, { generator = rng })
    print(bits(dropout(sm.ones({ 9, 17 }, options))))
    return
end

-- Random123 known-answer vectors for Philox4x32 with ten rounds.
local vectors = {
    { { 0, 0, 0, 0, 0, 0 }, { 0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8 } },
    { { 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff },
        { 0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd } },
    { { 0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344, 0xa4093822, 0x299f31d0 },
        { 0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1 } },
}
for index, vector in ipairs(vectors) do
    local actual = { prng.block(unpack(vector[1])) }
    for slot, expected in ipairs(vector[2]) do
        assert(actual[slot] == expected, ("Philox vector %d word %d"):format(index, slot))
    end
end

local key = sm.random.key(0)
local uniform = sm.rand({ 4 }, key, options)
check.tensor(uniform, { 4 }, { 0x6627e8 / 2^24, 0xe169c5 / 2^24, 0xbc57ac / 2^24, 0x9b00db / 2^24 })
assert(uniform:dtype() == "float32" and not uniform:requires_grad())
check.fails("keys are immutable", function() key.seed = 7 end)

local seed = 9007199254740993ULL
local rng = sm.random.generator(seed)
assert(bits(sm.rand({ 17 }, rng, options)) == bits(sm.rand({ 17 }, sm.random.key(seed), options)))
assert(rng:state_dict().block_low == 5)
local saved = rng:state_dict()
assert(sm.rand({ 0, 5 }, rng, options):numel() == 0 and rng:state_dict().block_low == 5)
local normal = sm.randn({ 17 }, rng, options)
assert(rng:state_dict().block_low == 10)
rng:load_state_dict(saved)
assert(bits(sm.randn({ 17 }, rng, options)) == bits(normal))
assert(sm.rand({}, rng, options):numel() == 1)

local carry = sm.random.generator(0)
local near_wrap = carry:state_dict()
near_wrap.block_low, near_wrap.block_high = 0xffffffff, 0xa1b2c3d4
carry:load_state_dict(near_wrap)
local expected = {}
for offset = 0, 1 do
    local low = offset == 0 and near_wrap.block_low or 0
    local high = near_wrap.block_high + offset
    local words = { prng.block(low, high, 0, 0, 0, 0) }
    for _, word in ipairs(words) do expected[#expected + 1] = math.floor(word / 256) / 2^24 end
end
check.tensor(sm.rand({ 8 }, carry, options), { 8 }, expected)
local after = carry:state_dict()
assert(after.block_low == 1 and after.block_high == 0xa1b2c3d5)
check.fails("unsupported random generator state", function() carry:load_state_dict({ version = 2 }) end)
assert(carry:state_dict().block_low == after.block_low)
near_wrap.block_low, near_wrap.block_high = 0xffffffff, 0xffffffff
carry:load_state_dict(near_wrap)
check.fails("counter exhausted", function() return sm.rand({ 1 }, carry, options) end)
assert(carry:state_dict().block_low == 0xffffffff and carry:state_dict().block_high == 0xffffffff)

local epoch_key = sm.random.fold_in(sm.random.key(seed), 5)
local function sample_for(id)
    return bits(sm.randn({ 9 }, sm.random.fold_in(epoch_key, id), options))
end
local samples = { sample_for(1), sample_for(2), sample_for(3) }
assert(samples[1] ~= samples[2] and samples[2] ~= samples[3])
for id = 3, 1, -1 do assert(sample_for(id) == samples[id], "keyed draw changed with sample order") end
assert(sample_for(1) ~= bits(sm.randn({ 9 }, sm.random.fold_in(sm.random.fold_in(sm.random.key(seed), 6), 1), options)))
check.fails("requires float32", function() sm.rand({ 2 }, rng, { dtype = "bfloat16" }) end)
check.fails("expected a random generator or key", function() sm.rand({ 2 }, 42) end)
check.fails("requires an immutable random key", function()
    return sm.jit(function() return sm.rand({ 4 }, rng, options) end)()
end)

local n = 8195
local probe = sm.randn({ n }, epoch_key, options):to("cpu")
local mean, square = 0, 0
for i = 1, n do
    local value = probe:get(i)
    mean, square = mean + value, square + value * value
end
assert(math.abs(mean / n) < 0.04 and math.abs(square / n - 1) < 0.08, "unexpected normal samples")
if device == "cuda" then
    local left, right = sm.rand({ n }, epoch_key), sm.rand({ n }, epoch_key, options)
    assert(bits(left) == bits(right), "uniform Philox stream differs across CPU and CUDA")
    local reference = sm.randn({ n }, epoch_key)
    for i = 1, n do assert(math.abs(probe:get(i) - reference:get(i)) < 5e-6, "normal CPU/CUDA mismatch") end
end

print("PASS " .. device .. " Philox reference vectors, offsets, keyed draws, and seeded tensors")
