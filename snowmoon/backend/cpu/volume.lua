-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = {}

local function coordinates(index, shape)
    local w = index % shape[3]
    index = math.floor(index / shape[3])
    local h = index % shape[2]
    index = math.floor(index / shape[2])
    return math.floor(index / shape[1]), index % shape[1], h, w
end

local function covers(point, stride, padding, span, grid)
    return math.max(0, math.ceil((point + padding - span + 1) / stride)),
        math.min(grid - 1, math.floor((point + padding) / stride))
end

local function effective_kernel(plan, axis)
    return (plan.kernel[axis] - 1) * plan.dilation[axis] + 1
end

function cpu.unfold(output, plan, inputs)
    if output.count == 0 then return end
    local input = inputs[1]
    local data, result = input.buffer.data, output.buffer.data
    local sn, sd, sh, sw, sc = unpack(input.strides)
    local kd, kh, kw = unpack(plan.kernel)
    local depth, height, width = unpack(plan.volume)
    local channels, index = plan.channels, 0
    for window = 0, output.count / (kd * kh * kw * channels) - 1 do
        local n, od, oh, ow = coordinates(window, plan.grid)
        local base = input.offset + n * sn
        local z = od * plan.stride[1] - plan.padding[1]
        local y = oh * plan.stride[2] - plan.padding[2]
        local x = ow * plan.stride[3] - plan.padding[3]
        for dz = 0, kd - 1 do
            local iz = z + dz * plan.dilation[1]
            for dy = 0, kh - 1 do
                local iy = y + dy * plan.dilation[2]
                for dx = 0, kw - 1 do
                    local ix = x + dx * plan.dilation[3]
                    local valid = iz >= 0 and iz < depth and iy >= 0 and iy < height and ix >= 0 and ix < width
                    local offset = base + iz * sd + iy * sh + ix * sw
                    for c = 0, channels - 1 do
                        result[index] = valid and data[offset + c * sc] or 0
                        index = index + 1
                    end
                end
            end
        end
    end
end

function cpu.fold(output, plan, inputs)
    local input = inputs[1]
    local source, target = input.buffer.data, output.buffer.data
    local sn, sd, sh, sw, skd, skh, skw, sc = unpack(input.strides)
    local sz, sy, sx = unpack(plan.stride)
    local pz, py, px = unpack(plan.padding)
    local dz, dy, dx = unpack(plan.dilation)
    local span_d, span_h, span_w = effective_kernel(plan, 1), effective_kernel(plan, 2), effective_kernel(plan, 3)
    local channels = plan.channels
    for index = 0, output.count - 1 do
        local n, z, y, x = coordinates(math.floor(index / channels), plan.volume)
        local first_d, last_d = covers(z, sz, pz, span_d, plan.grid[1])
        local first_h, last_h = covers(y, sy, py, span_h, plan.grid[2])
        local first_w, last_w = covers(x, sx, px, span_w, plan.grid[3])
        local base, total = input.offset + n * sn + index % channels * sc, 0
        for od = first_d, last_d do
            local tap_d = z + pz - od * sz
            if tap_d % dz == 0 then
                local plane = base + od * sd + tap_d / dz * skd
                for oh = first_h, last_h do
                    local tap_h = y + py - oh * sy
                    if tap_h % dy == 0 then
                        local row = plane + oh * sh + tap_h / dy * skh
                        for ow = first_w, last_w do
                            local tap_w = x + px - ow * sx
                            if tap_w % dx == 0 then total = total + source[row + ow * sw + tap_w / dx * skw] end
                        end
                    end
                end
            end
        end
        target[index] = total
    end
end

local function adaptive_bounds(index, input, output)
    return math.floor(index * input / output), math.floor(((index + 1) * input - 1) / output)
end

local function pool_bounds(plan, index, axis)
    local size = plan.volume[axis]
    if plan.adaptive then return adaptive_bounds(index, size, plan.grid[axis]) end
    local origin = index * plan.stride[axis] - plan.padding[axis]
    local dilation = plan.dilation[axis]
    local first = origin + math.max(0, math.ceil(-origin / dilation)) * dilation
    local last = origin + math.min(plan.kernel[axis] - 1, math.floor((size - 1 - origin) / dilation)) * dilation
    return first, last
end

local function pool_covers(plan, point, axis)
    if plan.adaptive then return adaptive_bounds(point, plan.grid[axis], plan.volume[axis]) end
    return covers(point, plan.stride[axis], plan.padding[axis], effective_kernel(plan, axis), plan.grid[axis])
end

local function divisor(plan, od, oh, ow)
    if plan.divisor then return plan.divisor end
    if plan.adaptive then
        local low_d, high_d = pool_bounds(plan, od, 1)
        local low_h, high_h = pool_bounds(plan, oh, 2)
        local low_w, high_w = pool_bounds(plan, ow, 3)
        return (high_d - low_d + 1) * (high_h - low_h + 1) * (high_w - low_w + 1)
    end
    local pz, py, px = unpack(plan.padding)
    local z, y, x = od * plan.stride[1] - pz, oh * plan.stride[2] - py, ow * plan.stride[3] - px
    local nd, nh, nw = unpack(plan.volume)
    if not plan.include_padding then pz, py, px = 0, 0, 0 end
    return (math.min(nd + pz, z + plan.kernel[1]) - math.max(-pz, z))
        * (math.min(nh + py, y + plan.kernel[2]) - math.max(-py, y))
        * (math.min(nw + px, x + plan.kernel[3]) - math.max(-px, x))
end

function cpu.pool(output, plan, inputs)
    local input = inputs[1]
    local sn, sd, sh, sw, sc = unpack(input.strides)
    local dz, dy, dx = unpack(plan.dilation)
    local _, height, width = unpack(plan.volume)
    local channels = plan.channels
    local source, target = input.buffer.data, output.buffer.data
    local winners = plan.winners and plan.winners.buffer.data
    for index = 0, output.count - 1 do
        local n, od, oh, ow = coordinates(math.floor(index / channels), plan.grid)
        local first_d, last_d = pool_bounds(plan, od, 1)
        local first_h, last_h = pool_bounds(plan, oh, 2)
        local first_w, last_w = pool_bounds(plan, ow, 3)
        local base = input.offset + n * sn + index % channels * sc
        local value, winner = plan.maximum and -math.huge or 0, -1
        for iz = first_d, last_d, dz do
            for iy = first_h, last_h, dy do
                local row = base + iz * sd + iy * sh
                for ix = first_w, last_w, dx do
                    local sample = source[row + ix * sw]
                    if plan.maximum then
                        if winner == -1 or (value == value and (sample > value or sample ~= sample)) then
                            value, winner = sample, (iz * height + iy) * width + ix
                        end
                    else
                        value = value + sample
                    end
                end
            end
        end
        target[index] = plan.maximum and value or value / divisor(plan, od, oh, ow)
        if winners then winners[index] = winner end
    end
end

function cpu.pool_backward(output, plan, gradient)
    local sn, sd, sh, sw, sc = unpack(gradient.strides)
    local gd, gh, gw = unpack(plan.grid)
    local channels, height, width = plan.channels, plan.volume[2], plan.volume[3]
    local source, target = gradient.buffer.data, output.buffer.data
    local winners = plan.winners and plan.winners.buffer.data
    for index = 0, output.count - 1 do
        local n, z, y, x = coordinates(math.floor(index / channels), plan.volume)
        local first_d, last_d = pool_covers(plan, z, 1)
        local first_h, last_h = pool_covers(plan, y, 2)
        local first_w, last_w = pool_covers(plan, x, 3)
        local c = index % channels
        local base = gradient.offset + n * sn + c * sc
        local point, total = (z * height + y) * width + x, 0
        for od = first_d, last_d do
            for oh = first_h, last_h do
                local row = base + od * sd + oh * sh
                for ow = first_w, last_w do
                    local value = source[row + ow * sw]
                    if winners then
                        local at = ((n * gd + od) * gh * gw + oh * gw + ow) * channels + c
                        if winners[at] == point then total = total + value end
                    else
                        total = total + value / divisor(plan, od, oh, ow)
                    end
                end
            end
        end
        target[index] = total
    end
end

return cpu
