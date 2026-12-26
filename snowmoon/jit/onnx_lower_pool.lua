-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local spatial = require("snowmoon.jit.onnx_lower_spatial")
local tensor = require("snowmoon.core.tensor")

local pool = { kinds = { pool2d = true, pool3d = true } }

function pool.translate(env, kind, args, output)
    local math_arg, emit, indices, initializer, scalar =
        env.math_arg, env.emit, env.indices, env.initializer, env.scalar
    if kind == "pool2d" then
        local source = math_arg(1, output.dtype)
        local kh, kw, sh, sw, ph, pw = args[2], args[3], args[4], args[5], args[6], args[7]
        local maximum, include_padding, ceil_mode = args[8], args[9], args[10]
        assert(#source.shape == 4, "ONNX pool2d expects [batch, height, width, channels]")
        assert(output.shape[2] > 0 and output.shape[3] > 0,
            "ONNX pool2d requires positive output spatial extents")
        local nchw, pooled = { name = output.name .. "_nchw" }, { name = output.name .. "_pooled" }
        emit("Transpose", { source }, nchw, { { "perm", { 0, 3, 1, 2 } } })
        local attrs = {
            { "kernel_shape", { kh, kw } }, { "strides", { sh, sw } }, { "pads", { ph, pw, ph, pw } },
            { "ceil_mode", ceil_mode and 1 or 0 },
        }
        if maximum then
            emit("MaxPool", { nchw }, pooled, attrs)
        elseif ceil_mode and include_padding then
            local padded_input = { name = output.name .. "_padded" }
            local padded_nchw = { name = output.name .. "_padded_nchw" }
            emit("Pad", { source, indices({ 0, ph, pw, 0, 0, ph, pw, 0 }, { 8 }, "int64"),
                scalar(0, output.dtype) }, padded_input)
            emit("Transpose", { padded_input }, padded_nchw, { { "perm", { 0, 3, 1, 2 } } })
            emit("AveragePool", { padded_nchw }, pooled,
                { { "kernel_shape", { kh, kw } }, { "strides", { sh, sw } }, { "pads", { 0, 0, 0, 0 } },
                  { "ceil_mode", 1 }, { "count_include_pad", 0 } })
        else
            attrs[#attrs + 1] = { "count_include_pad", (not ceil_mode and include_padding) and 1 or 0 }
            emit("AveragePool", { nchw }, pooled, attrs)
        end
        emit("Transpose", { pooled }, output, { { "perm", { 0, 2, 3, 1 } } })
    else
        local source = math_arg(1, output.dtype)
        local kernel, strides, padding, dilation = args[2], args[3], args[4], args[5]
        local maximum, ceil_mode, include_padding, divisor = args[6], args[7], args[8], args[9]
        assert(#source.shape == 5, "ONNX pool3d expects [batch, depth, height, width, channels]")
        assert(output.shape[2] > 0 and output.shape[3] > 0 and output.shape[4] > 0,
            "ONNX pool3d requires positive output spatial extents")
        local dilated = dilation[1] ~= 1 or dilation[2] ~= 1 or dilation[3] ~= 1
        -- Ceil mode extends the final window without counting the added cells in the divisor.
        if not maximum and (ceil_mode or dilated or divisor ~= nil) then
            local batch, depth, height, width, channels = unpack(source.shape)
            local unfold_env, unfold_args = env, args
            if ceil_mode then
                local padded_shape = { batch }
                local before, after = { 0, 0, 0 }, { 0, 0, 0 }
                local dimensions = { depth, height, width }
                for axis = 1, 3 do
                    local out = output.shape[axis + 1]
                    local need = (out - 1) * strides[axis] + (kernel[axis] - 1) * dilation[axis] + 1
                    local minimum = dimensions[axis] + 2 * padding[axis]
                    if need < minimum then need = minimum end
                    before[axis] = padding[axis]
                    after[axis] = need - padding[axis] - dimensions[axis]
                    padded_shape[axis + 1] = need
                end
                padded_shape[5] = channels
                local padded = { name = output.name .. "_padded", shape = padded_shape, dtype = output.dtype }
                emit("Pad", { source, indices({ 0, before[1], before[2], before[3], 0,
                    0, after[1], after[2], after[3], 0 }, { 10 }, "int64"), scalar(0, output.dtype) }, padded)
                local original_arg = env.arg
                unfold_env = {}
                for key, value in pairs(env) do unfold_env[key] = value end
                unfold_env.arg = function(index, format)
                    if index == 1 then return padded end
                    return original_arg(index, format)
                end
                unfold_args = {}
                for key, value in pairs(args) do unfold_args[key] = value end
                unfold_args[4] = { 0, 0, 0 }
            end
            local unfolded = { name = output.name .. "_unfolded",
                shape = { batch, output.shape[2], output.shape[3], output.shape[4],
                    kernel[1], kernel[2], kernel[3], channels }, dtype = output.dtype }
            spatial.translate(unfold_env, "unfold3d", unfold_args, unfolded)
            local summed = { name = output.name .. "_summed" }
            emit("ReduceSum", { unfolded, indices({ 4, 5, 6 }, { 3 }, "int64") }, summed,
                { { "keepdims", 0 } })
            if divisor ~= nil then
                emit("Div", { summed, scalar(divisor, output.dtype) }, output)
            else
                local values = {}
                local out_d, out_h, out_w = output.shape[2], output.shape[3], output.shape[4]
                local pad_d = include_padding and padding[1] or 0
                local pad_h = include_padding and padding[2] or 0
                local pad_w = include_padding and padding[3] or 0
                for od = 0, out_d - 1 do
                    local z = od * strides[1] - padding[1]
                    local count_d = math.min(depth + pad_d, z + kernel[1]) - math.max(-pad_d, z)
                    for oh = 0, out_h - 1 do
                        local y = oh * strides[2] - padding[2]
                        local count_h = math.min(height + pad_h, y + kernel[2]) - math.max(-pad_h, y)
                        for ow = 0, out_w - 1 do
                            local x = ow * strides[3] - padding[3]
                            local count_w = math.min(width + pad_w, x + kernel[3]) - math.max(-pad_w, x)
                            values[#values + 1] = count_d * count_h * count_w
                        end
                    end
                end
                local denominators = tensor.new(values, { 1, out_d, out_h, out_w, 1 },
                    { dtype = output.dtype })
                emit("Div", { summed, initializer(denominators) }, output)
            end
        else
            local ncdhw, pooled = { name = output.name .. "_ncdhw" }, { name = output.name .. "_pooled" }
            emit("Transpose", { source }, ncdhw, { { "perm", { 0, 4, 1, 2, 3 } } })
            local attrs = {
                { "kernel_shape", kernel }, { "strides", strides },
                { "pads", { padding[1], padding[2], padding[3], padding[1], padding[2], padding[3] } },
                { "ceil_mode", ceil_mode and 1 or 0 },
            }
            if maximum then
                attrs[#attrs + 1] = { "dilations", dilation }
                emit("MaxPool", { ncdhw }, pooled, attrs)
            else
                attrs[#attrs + 1] = { "count_include_pad", include_padding and 1 or 0 }
                emit("AveragePool", { ncdhw }, pooled, attrs)
            end
            emit("Transpose", { pooled }, output, { { "perm", { 0, 2, 3, 4, 1 } } })
        end
    end
end

return pool
