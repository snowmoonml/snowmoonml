-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return function(output, plan, inputs)
    if output.count == 0 then return end
    local source = plan.explicit and inputs[1]
    local width, time = plan.width, plan.time
    local half = width / 2
    local data = output.buffer.data
    local frequencies = {}
    for pair = 0, half - 1 do
        frequencies[pair] = plan.base ^ (-pair / half)
    end
    for row = 0, output.count / width - 1 do
        local position = row + plan.offset
        if source then
            local at = source.offset + math.floor(row / time) * plan.batch_stride + row % time * plan.time_stride
            position = tonumber(source.buffer.data[at])
        end
        local scaling = plan.scaling or 1
        local effective = scaling == 1 and position or position / scaling
        for pair = 0, half - 1 do
            local phase = effective * frequencies[pair]
            data[row * width + pair] = math.cos(phase)
            data[row * width + pair + half] = math.sin(phase)
        end
    end
end
