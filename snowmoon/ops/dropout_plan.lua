local dtype = require("snowmoon.core.dtype")

return function(shape, probability, seed)
    assert(type(probability) == "number" and probability >= 0 and probability < 1,
        "dropout probability must be in [0, 1)")
    assert(type(seed) == "number" and seed >= 0 and seed < 2^32 and seed % 1 == 0,
        "dropout seed must be an unsigned 32-bit integer")
    return { shape = shape, threshold = math.floor(probability * 2^32),
        seed = seed, scale = dtype.scalar(1 / (1 - probability)), probability = probability }
end
