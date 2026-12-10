local layout = require("snowmoon.core.layout")

local cpu = {}

local function read(input, strides, shape, index)
    if input.buffer then
        return input.buffer.data[layout.offset(index, shape, strides, input.offset)]
    end
    return input.scalar
end

cpu.read = read

function cpu.unary(operation)
    return function(output, plan, inputs)
        local data = output.buffer.data
        for index = 0, output.count - 1 do
            data[index] = operation(read(inputs[1], plan.input_strides[1], plan.shape, index))
        end
    end
end

function cpu.binary(operation)
    return function(output, plan, inputs)
        local data = output.buffer.data
        for index = 0, output.count - 1 do
            local left = read(inputs[1], plan.input_strides[1], plan.shape, index)
            local right = read(inputs[2], plan.input_strides[2], plan.shape, index)
            data[index] = operation(left, right)
        end
    end
end

function cpu.where(output, plan, inputs)
    local data = output.buffer.data
    for index = 0, output.count - 1 do
        local condition = read(inputs[1], plan.input_strides[1], plan.shape, index)
        local branch = condition ~= 0 and 2 or 3
        data[index] = read(inputs[branch], plan.input_strides[branch], plan.shape, index)
    end
end

function cpu.copy(destination, source)
    local target_data, source_data = destination.buffer.data, source.buffer.data
    for index = 0, source.count - 1 do
        local offset = layout.offset(index, destination.shape, destination.strides, destination.offset)
        target_data[offset] = source_data[source.offset + index]
    end
end

function cpu.pack(destination, source)
    for index = 0, source.count - 1 do
        local offset = layout.offset(index, source.shape, source.strides, source.offset)
        destination[index] = source.buffer.data[offset]
    end
end

return cpu
