local cpu = require("snowmoon.backend.cpu.concat")
local cuda = require("snowmoon.backend.cuda.concat")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function shape(inputs, axis, requested_dtype, casting)
    local result_shape = layout.copy(inputs[1].shape)
    local rank = #result_shape
    layout.index(axis, rank, "concat axis")
    result_shape[axis] = 0
    local result_dtype = requested_dtype or inputs[1].buffer.dtype
    for _, input in ipairs(inputs) do
        assert(#input.shape == rank, "concat tensors must have the same rank")
        for dimension = 1, rank do
            assert(dimension == axis or input.shape[dimension] == result_shape[dimension],
                "concat shapes must match outside the selected axis")
        end
        result_shape[axis] = result_shape[axis] + input.shape[axis]
        if not requested_dtype then
            result_dtype = assert(dtype.promote_same_family(result_dtype, input.buffer.dtype),
                "concat needs an explicit dtype or input casts to mix integers and floats")
        end
    end
    local strides = layout.contiguous(result_shape)
    local integer_result = dtype.is_integer(result_dtype)
    local segments, position, checked_integer_cast = {}, 0, nil
    for slot, input in ipairs(inputs) do
        local source_dtype = input.buffer.dtype
        local safe = dtype.can_cast_safely(source_dtype, result_dtype)
        if not safe then
            assert(casting == "unsafe", ("concat cannot safely cast %s to %s"):format(source_dtype, result_dtype))
            if integer_result and input.count > 0 then
                checked_integer_cast = "concat cast value out of range for " .. result_dtype
            end
        end
        segments[slot] = { offset = position * strides[axis], first = position + 1,
            last = position + input.shape[axis],
            contiguous = source_dtype == result_dtype and layout.is_contiguous(input)
                and layout.is_contiguous({ count = input.count, shape = input.shape, strides = strides }) }
        position = position + input.shape[axis]
    end
    return { shape = result_shape, dtype = result_dtype, axis = axis, segments = segments,
        checked_integer_cast = checked_integer_cast, stop_gradient = integer_result }
end

registry.define{
    name = "concat", variadic = true, parameters = 3, internal = true,
    mixed_dtypes = true, integer = true, bfloat16 = true, shape = shape,
    forward = { cpu = cpu, cuda = cuda },
    backward = function(gradient, node)
        local results = {}
        for slot = 1, node.arity do
            if node.parents[slot] then
                local segment = node.plan.segments[slot]
                results[slot] = gradient:slice(node.plan.axis, segment.first, segment.last)
            end
        end
        return unpack(results, 1, node.arity)
    end,
}

return function(tensors, axis, options)
    local count = layout.dense_length(tensors, "concat tensors", tensor.state)
    assert(count > 0, "concat expects at least one tensor")
    assert(options == nil or type(options) == "table", "concat options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "dtype" or key == "casting", "unknown concat option: " .. tostring(key))
    end
    local casting = options.casting == nil and "safe" or options.casting
    assert(casting == "safe" or casting == "unsafe", "concat casting must be 'safe' or 'unsafe'")
    local result_dtype
    if options.dtype ~= nil then result_dtype = dtype.resolve(options.dtype).name end
    local arguments = layout.copy(tensors)
    arguments[count + 1], arguments[count + 2], arguments[count + 3] = axis, result_dtype, casting
    return registry.call("concat", unpack(arguments, 1, count + 3))
end
