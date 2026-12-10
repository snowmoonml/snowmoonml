local ffi = require("ffi")
local layout = require("snowmoon.core.layout")

local indexed = {}

local function each_index(plan, indices, visit)
    local data = indices.buffer.data
    for item = 0, indices.count - 1 do
        local label = data[layout.offset(item, indices.shape, indices.strides, indices.offset)]
        assert(label >= 1 and label <= plan.classes and label % 1 == 0, plan.label .. " class out of range")
        local row, column = label - 1, 0
        if plan.by_row then row, column = item, label - 1 end
        visit(item, row, column)
    end
end

function indexed.forward(output, plan, inputs)
    local matrix, indices = inputs[1], inputs[2]
    local source, result = matrix.buffer.data, output.buffer.data
    local row_stride, column_stride = unpack(matrix.strides)
    local width = plan.width
    each_index(plan, indices, function(item, row, column)
        local base = matrix.offset + row * row_stride + column * column_stride
        for dim = 0, width - 1 do result[item * width + dim] = source[base + dim * column_stride] end
    end)
end

function indexed.backward(output, plan, indices, gradient)
    if output.count == 0 then return end
    local result, source = output.buffer.data, gradient.buffer.data
    ffi.fill(result, output.count * ffi.sizeof("float"))
    local width, columns = plan.width, output.shape[2]
    each_index(plan, indices, function(item, row, column)
        for dim = 0, width - 1 do
            local at = layout.offset(item * width + dim, gradient.shape, gradient.strides, gradient.offset)
            local to = row * columns + column + dim
            result[to] = result[to] + source[at]
        end
    end)
end

return indexed
