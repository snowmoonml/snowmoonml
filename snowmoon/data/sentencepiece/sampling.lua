-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Explicit-RNG sampling support for SentencePiece inference.
--
-- Scalar draws use Snowmoon's Philox stream with the same block/attempt/domain
-- conventions as core random operations: Bernoulli uses domain 3 (including
-- fractional-threshold attempts) and categorical uses domain 4 with 53-bit
-- uniforms. Random keys are stateless and advance a local counter per call;
-- mutable generators advance one block per draw so their state_dict/load_state_dict
-- can checkpoint sampling progress.

local prng = require("snowmoon.core.prng")
local models = require("snowmoon.data.sentencepiece.models")

local sampling = {}
local methods = {}
local sampler_mt = { __index = methods }

local function random_word(counter, low, high, attempt, domain)
    local a, b = prng.block_at(counter, low, high, attempt, domain)
    return prng.counter(a, b < 0 and b + 4294967296 or b)
end

local function uniform53(counter, low, high, domain)
    return tonumber(random_word(counter, low, high, 0, domain) / 2048ULL) * 2^-53
end

local function coin(counter, low, high, probability)
    local attempt = 0
    local p = probability
    while p > 0 do
        local scaled = p * 4294967296
        local limit = math.floor(scaled)
        local word = tonumber(random_word(counter, low, high, attempt, 3) % 4294967296ULL)
        if word ~= limit then return word < limit end
        p, attempt = scaled - limit, attempt + 1
    end
    return false
end

local function sanitize_probs(weights)
    local pruned, total, last = {}, 0, 0
    for index = 1, #weights do
        local weight = weights[index]
        if type(weight) == "number" and weight == weight and weight < math.huge and weight > 0 then
            pruned[index] = weight
            total = total + weight
            last = index
        else
            pruned[index] = 0
        end
    end
    if total <= 0 then
        assert(#weights > 0, "SentencePiece categorical sampling requires at least one weight")
        pruned[1], total, last = 1, 1, 1
    end
    return pruned, total, last
end

local function reserve_draw(self)
    local source = self._source
    assert(source ~= nil, "SentencePiece stochastic sampling requires a random key or generator in source")
    if self._is_key then
        local position = self._counter
        self._counter = position + 1ULL
        return self._low, self._high, position, nil, nil
    end
    local low, high, position, stream, next_position = prng.reserve(source, 1)
    return low, high, position, stream, next_position
end

function methods:coin(probability)
    assert(type(probability) == "number" and probability == probability
        and probability >= 0 and probability <= 1,
        "SentencePiece Bernoulli probability must be finite and in [0, 1]")
    local low, high, position, stream, next_position = reserve_draw(self)
    local result = coin(position, low, high, probability)
    if stream then stream.position = next_position end
    return result
end

function methods:categorical(weights)
    assert(type(weights) == "table" and #weights > 0,
        "SentencePiece categorical sampling requires a nonempty weight array")
    local cdf, total, last = sanitize_probs(weights)
    local running = 0
    for index = 1, last do
        running = running + cdf[index]
        cdf[index] = running
    end
    local low, high, position, stream, next_position = reserve_draw(self)
    local target = uniform53(position, low, high, 4) * total
    local first, stop = 1, last
    while first < stop do
        local middle = math.floor((first + stop) / 2)
        if cdf[middle] > target then stop = middle else first = middle + 1 end
    end
    if stream then stream.position = next_position end
    return first
end

function sampling.new_sampler(source)
    assert(source == nil or prng.is_key(source) or prng.is_generator(source),
        "SentencePiece sample_encode source must be a random key or generator")
    local self = setmetatable({ _source = source, _is_key = false, _counter = 0ULL }, sampler_mt)
    if source ~= nil and prng.is_key(source) then
        self._is_key = true
        self._low, self._high = prng.reserve(source, 1)
    end
    return self
end

local function log_add(first, left, right)
    if first then return right end
    local vmin, vmax = math.min(left, right), math.max(left, right)
    if vmax > vmin + 50 then return vmax end
    return vmax + math.log(1 + math.exp(vmin - vmax))
end

local function unigram_lattice_sample(self, normalized, alpha, sampler)
    if normalized == "" then return {} end
    local lattice = models.unigram_lattice(self, normalized)
    local length = lattice.length
    local values = { [lattice.bos] = 0.0 }
    for position = 0, length do
        local predecessors = lattice.end_nodes[position] or {}
        local rnodes
        if position == length then
            rnodes = { lattice.eos }
        else
            rnodes = lattice.start_nodes[position] or {}
        end
        for _, rnode in ipairs(rnodes) do
            local total, first = nil, true
            for _, lnode in ipairs(predecessors) do
                local term = alpha * (lnode.score or 0.0) + values[lnode]
                total = log_add(first, total, term)
                first = false
            end
            values[rnode] = total or 0.0
        end
    end
    local z = values[lattice.eos]
    local position = length
    local results = {}
    local steps = 0
    while true do
        local predecessors = lattice.end_nodes[position]
        if predecessors == nil or #predecessors == 0 then break end
        local weights = {}
        for index, lnode in ipairs(predecessors) do
            local value = values[lnode] + alpha * (lnode.score or 0.0) - z
            weights[index] = math.exp(value)
        end
        local choice = sampler:categorical(weights)
        local lnode = predecessors[choice]
        if lnode == lattice.bos then break end
        results[#results + 1] = lnode
        z = values[lnode]
        position = lnode.start_pos
        steps = steps + 1
        assert(steps <= length + 1, "SentencePiece lattice sampling cycle")
    end
    for index = 1, math.floor(#results / 2) do
        local mirror = #results - index + 1
        results[index], results[mirror] = results[mirror], results[index]
    end
    return results
end

local function unigram_nbest_sample(self, normalized, nbest_size, alpha, sampler)
    local paths = models.unigram_nbest(self, normalized, nbest_size)
    assert(#paths > 0, "SentencePiece NBestEncode returns empty result.")
    local logs, maximum = {}, -math.huge
    for index = 1, #paths do
        local value = alpha * paths[index].score
        logs[index] = value
        if value > maximum then maximum = value end
    end
    local weights = {}
    for index = 1, #paths do
        local weight = math.exp(logs[index] - maximum)
        if weight == weight and weight < math.huge and weight > 0 then
            weights[index] = weight
        else
            weights[index] = 0
        end
    end
    local chosen = sampler:categorical(weights)
    return paths[chosen].items
end

sampling.unigram_lattice_sample = unigram_lattice_sample
sampling.unigram_nbest_sample = unigram_nbest_sample

return sampling
