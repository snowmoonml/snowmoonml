local cpu = require("snowmoon.backend.cpu.random")
local cuda = require("snowmoon.backend.cuda.random")
local capture = require("snowmoon.core.capture")
local device = require("snowmoon.core.device")
local layout = require("snowmoon.core.layout")
local prng = require("snowmoon.core.prng")
local tensor = require("snowmoon.core.tensor")

local function sample(shape, source, options, normal)
    capture.require_eager("sampling random tensors")
    layout.dense_length(shape, "random shape")
    shape = layout.copy(shape)
    local _, count = layout.contiguous(shape)
    assert(options == nil or type(options) == "table", "random options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "device" or key == "dtype", "unknown random option: " .. tostring(key))
    end
    assert(options.dtype == nil or options.dtype == "float32", "random sampling currently requires float32")
    local target = device.normalize(options.device)
    local low, high, position, stream, next_position = prng.reserve(source, math.ceil(count / 4))
    local output = tensor.empty(shape, target, "float32")
    if count > 0 then
        local backend = target == "cuda" and cuda or cpu
        backend(tensor.state(output), low, high, position, normal)
    end
    if stream then stream.position = next_position end
    return output
end

local function rand(shape, source, options)
    return sample(shape, source, options, false)
end

local function randn(shape, source, options)
    return sample(shape, source, options, true)
end

return { rand = rand, randn = randn, key = prng.key, generator = prng.generator, fold_in = prng.fold_in }
