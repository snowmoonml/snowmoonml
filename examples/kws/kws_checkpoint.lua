-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local dtype = require("snowmoon.core.dtype")
local legacy = require("examples.training_checkpoint")

local kws_checkpoint = {}

local function new_hash()
    local a, b, length = 0, 0, 0
    local hash = {}
    function hash.feed(text)
        text = tostring(text)
        length = length + #text
        for index = 1, #text do
            local byte = text:byte(index)
            a = (a * 257 + byte) % 2147483647
            b = (b * 65599 + byte) % 2147483629
        end
    end
    function hash.field(value)
        local text = tostring(value)
        hash.feed(#text .. ":" .. text .. ";")
    end
    function hash.finish() return ("%d-%d-%d"):format(length, a, b) end
    return hash
end

function kws_checkpoint.model_identity(network)
    local values = network:state_view()
    local names = {}
    for name in pairs(values) do names[#names + 1] = name end
    table.sort(names)
    local hash = new_hash()
    hash.field("kws-model-v1")
    hash.field(#names)
    for _, name in ipairs(names) do
        local value = values[name]
        local state = assert(require("snowmoon.core.tensor").state(value), "model state must be a tensor")
        local contiguous = value:detach():contiguous():to("cpu")
        local host = assert(require("snowmoon.core.tensor").state(contiguous))
        local format = dtype.resolve(host.buffer.dtype)
        hash.field(name)
        hash.field(host.buffer.dtype)
        hash.field(table.concat(host.shape, ","))
        local bytes = host.count * format.bytes
        if bytes > 0 then
            hash.feed(ffi.string(host.buffer.data + host.offset, bytes))
        end
    end
    return hash.finish()
end

local function named(path)
    local file = assert(io.open(path, "rb"), "cannot read KWS checkpoint: " .. path)
    local prefix = file:read(13)
    file:close()
    return prefix == "Snowmoon chec" or (prefix and prefix:sub(1, 8) == "Snowmoon")
end

local function record(initial, validate)
    local current = initial
    return {
        state_dict = function() return current end,
        prepare_load_state_dict = function(_, saved)
            assert(type(saved) == "table" and not getmetatable(saved), "invalid KWS training checkpoint state")
            validate(saved)
            return function() current = saved end
        end,
        get = function() return current end,
    }
end

function kws_checkpoint.save(path, network, optimizer, state, options)
    local component = record(state, function(saved)
        assert(type(saved) == "table" and not getmetatable(saved), "invalid KWS training checkpoint state")
        for key in pairs(saved) do
            assert(key == "format" or key == "step" or key == "seed" or key == "batch_size" or key == "lr"
                or key == "data_identity" or key == "sampler_version" or key == "sampler_state",
                "unknown KWS training checkpoint field: " .. tostring(key))
        end
        assert(saved.format == 1 and saved.sampler_version == 1, "unsupported KWS training checkpoint format")
        assert(type(saved.step) == "number" and saved.step >= 0 and saved.step < 2^53
            and saved.step % 1 == 0, "invalid KWS checkpoint step")
        assert(type(saved.seed) == "number" and saved.seed >= 1 and saved.seed < 2147483647
            and saved.seed % 1 == 0, "invalid KWS checkpoint seed")
        assert(type(saved.batch_size) == "number" and saved.batch_size >= 1 and saved.batch_size % 1 == 0,
            "invalid KWS checkpoint batch size")
        assert(type(saved.lr) == "number" and saved.lr > 0 and saved.lr < math.huge,
            "invalid KWS checkpoint learning rate")
        assert(type(saved.data_identity) == "string" and saved.data_identity ~= "",
            "invalid KWS checkpoint data identity")
        assert(type(saved.sampler_state) == "number" and saved.sampler_state >= 1
            and saved.sampler_state < 2147483647 and saved.sampler_state % 1 == 0,
            "invalid KWS checkpoint sampler state")
    end)
    sm.checkpoint.save(path, { model = network, optimizer = optimizer, training = component },
        { overwrite = options and options.overwrite == true })
    return component:get()
end

function kws_checkpoint.load(path, network, optimizer, validate)
    if named(path) then
        local state
        local component = {
            state_dict = function() return state end,
            prepare_load_state_dict = function(_, saved)
                assert(type(saved) == "table" and not getmetatable(saved), "invalid KWS training checkpoint state")
                if validate then validate(saved) end
                return function() state = saved end
            end,
        }
        sm.checkpoint.load(path, { model = network, optimizer = optimizer, training = component })
        return state, "named"
    end
    local steps = legacy.load(path, network:parameters())
    sm.no_grad(function() network.completed_updates:set_(steps) end)
    return { format = 1, step = steps, seed = 9137, batch_size = 32, lr = 0.001,
        data_identity = nil, sampler_version = 1, sampler_state = nil }, "legacy"
end

function kws_checkpoint.load_weights(path, network)
    if named(path) then
        sm.checkpoint.load_weights(path, network, { component = "model" })
        return tonumber(network.completed_updates:get()), "named"
    end
    local steps = legacy.load(path, network:parameters())
    sm.no_grad(function() network.completed_updates:set_(steps) end)
    return steps, "legacy"
end

return kws_checkpoint
