local root = ...
package.path = root .. "/?.lua;" .. package.path

local layout = require("snowmoon.core.layout")
local dtype = require("snowmoon.core.dtype")
local tensor = require("snowmoon.core.tensor")
local concat, format = table.concat, string.format
local min, ceil = math.min, math.ceil

return function(value)
    local state = tensor.state(value)
    if not state then
        return nil
    end

    local rank, buffer = #state.shape, state.buffer
    local extents = {}
    for axis = 1, min(rank, 8) do
        extents[axis] = format("%.0f", state.shape[axis])
    end
    if rank > 8 then
        extents[#extents + 1] = "…"
    end
    local shape = rank == 0 and "scalar" or "[" .. concat(extents, " × ") .. "]"
    local preview = { label = "Tensor " .. shape .. " · " .. buffer.dtype .. " · " .. buffer.device, rows = {},
        omitted = state.count }
    if state.count == 0 or buffer.device ~= "cpu" then
        return preview
    end

    local columns = rank == 2 and state.shape[2] or 8
    local rows = rank == 2 and min(state.shape[1], 6) or min(ceil(state.count / columns), 3)
    local decode = dtype.resolve(buffer.dtype).decode
    for row = 1, rows do
        local values = {}
        local start = (row - 1) * columns
        for column = 1, min(columns, state.count - start, 8) do
            local offset = layout.offset(start + column - 1, state.shape, state.strides, state.offset)
            values[column] = format("%.6g", decode(buffer.data[offset]))
        end
        preview.rows[row] = values
        preview.omitted = preview.omitted - #values
    end
    return preview
end
