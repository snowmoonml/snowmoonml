-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local rope_scaling = require("snowmoon.ops.composites.rope_scaling")
local tensor = require("snowmoon.core.tensor")

local rope = { kinds = { rope_tables = true } }

function rope.translate(env, kind, args, output)
    local arg, cast, emit, initializer, scalar = env.arg, env.cast, env.emit, env.initializer, env.scalar
    local positions = arg(1)
    assert(positions.dtype == "int32" or positions.dtype == "int64",
        "ONNX rope_tables positions must be int32 or int64")
    local width, base, time, offset = args[2], args[3], args[4], args[5]
    local explicit = args[6] == true
    local scaling = args[7] or 1
    local yarn = args[8] == 1
    local half = math.floor(width / 2)
    local frequencies = {}
    local attention = 1
    if yarn then
        local factor = args[9]
        local original = args[10]
        local beta_fast = args[11]
        local beta_slow = args[12]
        local truncate = args[13] == 1
        attention = args[14] or 1
        local low, high = rope_scaling.yarn_range({
            original_max_position_embeddings = original,
            beta_fast = beta_fast, beta_slow = beta_slow, truncate = truncate,
        }, base, width)
        local span = high - low
        if span == 0 then span = 0.001 end
        for pair = 0, half - 1 do
            local extrapolation = base ^ (-pair / half)
            local ramp = (pair - low) / span
            if ramp < 0 then ramp = 0 elseif ramp > 1 then ramp = 1 end
            frequencies[pair + 1] = ((extrapolation / factor) * ramp + extrapolation * (1 - ramp)) / scaling
        end
    else
        for pair = 0, half - 1 do frequencies[pair + 1] = (base ^ (-pair / half)) / scaling end
    end
    local format = output.dtype
    local batched = explicit and #positions.shape == 2
    local position_tensor
    if explicit then
        local casted = { name = output.name .. "_positions" }
        cast(positions, casted, format)
        position_tensor = casted
    else
        local values = {}
        for row = 0, time - 1 do values[row + 1] = offset + row end
        position_tensor = initializer(tensor.new(values, { time }, { dtype = format }))
    end
    local position_shape = batched and { positions.shape[1], positions.shape[2], 1 } or
        (explicit and { positions.shape[1], 1 } or { time, 1 })
    local position_view = { name = output.name .. "_position_view" }
    if explicit or batched then
        emit("Reshape", { position_tensor, env.indices(position_shape, { #position_shape }, "int64") }, position_view)
    else
        emit("Reshape", { position_tensor, env.indices(position_shape, { #position_shape }, "int64") }, position_view)
    end
    local frequency_shape = batched and { 1, 1, half } or { 1, half }
    local frequency_info = initializer(tensor.new(frequencies, frequency_shape, { dtype = format }))
    local angle = { name = output.name .. "_angle" }
    emit("MatMul", { position_view, frequency_info }, angle)
    local cosine, sine = { name = output.name .. "_cos" }, { name = output.name .. "_sin" }
    emit("Cos", { angle }, cosine)
    emit("Sin", { angle }, sine)
    if attention ~= 1 then
        local scale = scalar(attention, format)
        local scaled_cos, scaled_sin = { name = output.name .. "_scaled_cos" },
            { name = output.name .. "_scaled_sin" }
        emit("Mul", { cosine, scale }, scaled_cos)
        emit("Mul", { sine, scale }, scaled_sin)
        cosine, sine = scaled_cos, scaled_sin
    end
    emit("Concat", { cosine, sine }, output, { { "axis", batched and 2 or 1 } })
end

return rope
