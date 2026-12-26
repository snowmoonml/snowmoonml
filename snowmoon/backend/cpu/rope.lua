-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return function(output, plan, inputs)
    if output.count == 0 then return end
    local source = plan.explicit and inputs[1]
    local width, time = plan.width, plan.time
    local half = width / 2
    local data = output.buffer.data
    local frequencies = {}
    if plan.yarn then
        local span = plan.high - plan.low
        if span == 0 then span = 0.001 end
        for pair = 0, half - 1 do
            local extrapolation = plan.base ^ (-pair / half)
            local ramp = (pair - plan.low) / span
            if ramp < 0 then ramp = 0 elseif ramp > 1 then ramp = 1 end
            frequencies[pair] = (extrapolation / plan.yarn_factor) * ramp + extrapolation * (1 - ramp)
        end
    else
        for pair = 0, half - 1 do
            frequencies[pair] = plan.base ^ (-pair / half)
        end
    end
    for row = 0, output.count / width - 1 do
        local position = row + plan.offset
        if source then
            local at = source.offset + math.floor(row / time) * plan.batch_stride + row % time * plan.time_stride
            position = tonumber(source.buffer.data[at])
        end
        local scaling = plan.scaling or 1
        local effective = scaling == 1 and position or position / scaling
        local attention = plan.yarn and plan.attention or 1
        for pair = 0, half - 1 do
            local phase = effective * frequencies[pair]
            data[row * width + pair] = math.cos(phase) * attention
            data[row * width + pair + half] = math.sin(phase) * attention
        end
    end
end
