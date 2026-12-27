-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local capture = require("snowmoon.core.capture")
local pool = require("snowmoon.ops.primitives.embedding_bag")
local parameter = require("snowmoon.nn.parameter")
local binding = require("snowmoon.nn.parameter_binding")
local precision = require("snowmoon.core.precision")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local op = registry.call
local random = require("snowmoon.core.random")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")
local fields = { seed = true, device = true, padding_index = true, weight = true, dtype = true }
local bag_fields = { seed = true, device = true, padding_index = true, weight = true, mode = true, dtype = true }
local functional_fields = { mode = true, padding_index = true, per_sample_weights = true }

local function storage_cast(weight, output)
    local state = tensor.state(weight)
    local storage = precision.activation_storage(state.buffer.device, state.buffer.dtype,
        capture.current() ~= nil or replay.current() ~= nil
        or registry.higher_order() or registry.forward_active())
    return storage and output:cast(storage) or output
end

local function forward(self, indices)
    local weight = self.weight
    if weight:dtype() == "bfloat16" then
        weight = weight:cast("float32")
        local result = self.zero_padding
            and op("embedding_lookup", weight, indices, true)
            or op("embedding_lookup", weight, indices)
        return storage_cast(self.weight, result:cast("bfloat16"))
    end
    if self.zero_padding then return storage_cast(self.weight, op("embedding_lookup", weight, indices, true)) end
    return storage_cast(self.weight, op("embedding_lookup", weight, indices))
end

local function make(name, run, classes, width, seed, device, options, allowed)
    assert(type(classes) == "number" and classes >= 1 and classes % 1 == 0,
        name .. " class count must be a positive integer")
    assert(type(width) == "number" and width >= 1 and width % 1 == 0, name .. " width must be a positive integer")
    local weight, zero_padding, format
    local shape = { classes, width }
    if type(seed) == "table" then
        assert(device == nil and options == nil, name .. " options cannot be combined with positional arguments")
        options = seed
        binding.options(options, allowed, name)
        device, seed = binding.device(options.device, options.weight), options.seed
        local supplied = tensor.state(options.weight)
        format = options.dtype
        if format == nil then format = supplied and supplied.buffer.dtype or "float32" end
        assert(format == "float32" or format == "float64" or format == "bfloat16",
            name .. " dtype must be float32 or bfloat16 or float64")
        if options.weight ~= nil then weight = binding.tensor(options.weight, shape, device, format, name .. " weight") end
    elseif options ~= nil then
        binding.options(options, { padding_index = true, dtype = true }, name)
        format = options.dtype or "float32"
        assert(format == "float32" or format == "float64" or format == "bfloat16",
            name .. " dtype must be float32 or bfloat16 or float64")
    else
        format = "float32"
    end
    if options ~= nil then
        assert(options.padding_index == nil or options.padding_index == 0, name .. " padding_index must be 0")
        zero_padding = options.padding_index == 0
    end
    local size = classes * width
    assert(size < 2^51, name .. " weights exceed the tensor allocation range")
    if not weight then
        local draw = seed == nil and math.random or random(seed)
        local values, bound = {}, math.sqrt(3 / width)
        for index = 1, size do values[index] = (2 * draw() - 1) * bound end
        weight = parameter(values, shape, device, format)
    end
    local layer = Module(run):register_parameter("weight", weight)
    layer.zero_padding = zero_padding
    return layer
end

local function pooling_mode(options)
    local mode = options.mode
    if mode == nil then mode = "mean" end
    assert(mode == "sum" or mode == "mean", "EmbeddingBag mode must be 'sum' or 'mean'")
    return mode
end

local function bag_forward(self, ids, offsets, per_sample_weights)
    if self.weight:dtype() == "bfloat16" then
        local result = pool(self.weight:cast("float32"), ids, offsets, self.mode, self.zero_padding, per_sample_weights)
        return storage_cast(self.weight, result:cast("bfloat16"))
    end
    return storage_cast(self.weight,
        pool(self.weight, ids, offsets, self.mode, self.zero_padding, per_sample_weights))
end

local embedding = {}

function embedding.Embedding(classes, width, seed, device, options)
    return make("Embedding", forward, classes, width, seed, device, options, fields)
end

function embedding.EmbeddingBag(classes, width, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "EmbeddingBag options must be a table")
    local mode = pooling_mode(options)
    local layer = make("EmbeddingBag", bag_forward, classes, width, options, nil, nil, bag_fields)
    layer.mode = mode
    return layer
end

function embedding.apply_bag(weight, ids, offsets, options)
    if options == nil then options = {} end
    binding.options(options, functional_fields, "embedding_bag")
    assert(options.padding_index == nil or options.padding_index == 0, "EmbeddingBag padding_index must be 0")
    local weight_state = assert(tensor.state(weight), "embedding_bag expects a weight tensor")
    if weight_state.buffer.dtype == "bfloat16" then
        return storage_cast(weight, pool(weight:cast("float32"), ids, offsets, pooling_mode(options),
            options.padding_index == 0, options.per_sample_weights):cast("bfloat16"))
    end
    return storage_cast(weight, pool(weight, ids, offsets, pooling_mode(options),
        options.padding_index == 0, options.per_sample_weights))
end

return embedding
