local layout = require("snowmoon.core.layout")
local dtype = require("snowmoon.core.dtype")
local openblas = require("snowmoon.backend.cpu.openblas")

local function dot_float32(a, b, row, column, plan)
    local value = 0
    for k = 0, plan.inner - 1 do
        value = value + a[row + k * plan.left_inner_stride] * b[column + k * plan.right_inner_stride]
    end
    return value
end

local decode = dtype.resolve("bfloat16").decode
local round = dtype.scalar
local function dot_bfloat16(a, b, row, column, plan)
    local value = 0
    for k = 0, plan.inner - 1 do
        local left = decode(a[row + k * plan.left_inner_stride])
        local right = decode(b[column + k * plan.right_inner_stride])
        value = round(value + round(left * right))
    end
    return value
end

return function(output, plan, inputs)
    if output.count == 0 then
        return
    end
    local left, right = inputs[1], inputs[2]
    local bfloat16 = left.buffer.dtype == "bfloat16"
    if not bfloat16 and openblas and openblas.matmul(output, plan, left, right) then
        return
    end
    local dot = bfloat16 and dot_bfloat16 or dot_float32
    local a, b, result = left.buffer.data, right.buffer.data, output.buffer.data
    local index = 0
    for batch = 0, plan.batches - 1 do
        local base_a = layout.offset(batch, plan.batch_shape, plan.left_batch_strides, left.offset)
        local base_b = layout.offset(batch, plan.batch_shape, plan.right_batch_strides, right.offset)
        for row = 0, plan.rows - 1 do
            local row_offset = base_a + row * plan.left_row_stride
            for column = 0, plan.columns - 1 do
                local column_offset = base_b + column * plan.right_column_stride
                result[index] = dot(a, b, row_offset, column_offset, plan)
                index = index + 1
            end
        end
    end
end
