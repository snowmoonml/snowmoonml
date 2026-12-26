-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local tensor = require("snowmoon.core.tensor")

local spatial = { kinds = {} }
for _, name in ipairs({ "adaptive_pool3d", "unfold1d", "unfold2d", "fold2d", "unfold3d", "fold3d" }) do
    spatial.kinds[name] = true
end

function spatial.translate(env, kind, args, output)
    local arg, math_arg, emit, indices, initializer, scalar =
        env.arg, env.math_arg, env.emit, env.indices, env.initializer, env.scalar
    if false then
        elseif kind == "adaptive_pool3d" then
            local source = math_arg(1, output.dtype)
            local grid, maximum = args[2], args[3]
            assert(#source.shape == 5, "ONNX adaptive_pool3d expects [batch, depth, height, width, channels]")
            assert(output.shape[2] > 0 and output.shape[3] > 0 and output.shape[4] > 0,
                "ONNX adaptive_pool3d requires positive output spatial extents")
            local kernel, strides, exact = {}, {}, true
            for axis = 1, 3 do
                local size = source.shape[axis + 1]
                assert(type(grid[axis]) == "number" and grid[axis] >= 1 and grid[axis] % 1 == 0,
                    "ONNX adaptive_pool3d grid must contain positive integers")
                if size % grid[axis] ~= 0 then exact = false end
                kernel[axis], strides[axis] = math.floor(size / grid[axis]), math.floor(size / grid[axis])
            end
            if exact then
                local ncdhw, pooled = { name = output.name .. "_ncdhw" }, { name = output.name .. "_pooled" }
                emit("Transpose", { source }, ncdhw, { { "perm", { 0, 4, 1, 2, 3 } } })
                local attrs = { { "kernel_shape", kernel }, { "strides", strides } }
                if maximum then
                    emit("MaxPool", { ncdhw }, pooled, attrs)
                else
                    attrs[#attrs + 1] = { "count_include_pad", 0 }
                    emit("AveragePool", { ncdhw }, pooled, attrs)
                end
                emit("Transpose", { pooled }, output, { { "perm", { 0, 2, 3, 4, 1 } } })
            else
                local out_d, out_h, out_w = output.shape[2], output.shape[3], output.shape[4]
                assert(out_d * out_h * out_w <= 4096,
                    "ONNX adaptive_pool3d output grid is too large for cell lowering")
                local function bounds(index, size, count)
                    return math.floor(index * size / count), math.floor(((index + 1) * size - 1) / count) + 1
                end
                local reduced_op = maximum and "ReduceMax" or "ReduceMean"
                local reduce_axes = indices({ 1, 2, 3 }, { 3 }, "int64")
                local expand_axes = indices({ 1, 2, 3 }, { 3 }, "int64")
                local depth_parts = {}
                for od = 0, out_d - 1 do
                    local d0, d1 = bounds(od, source.shape[2], grid[1])
                    local height_parts = {}
                    for oh = 0, out_h - 1 do
                        local h0, h1 = bounds(oh, source.shape[3], grid[2])
                        local width_parts = {}
                        for ow = 0, out_w - 1 do
                            local w0, w1 = bounds(ow, source.shape[4], grid[3])
                            local cell = { name = output.name .. "_cell_" .. od .. "_" .. oh .. "_" .. ow }
                            local reduced = { name = cell.name .. "_reduced" }
                            local expanded = { name = cell.name .. "_expanded" }
                            emit("Slice", { source, indices({ d0, h0, w0 }, { 3 }, "int64"),
                                indices({ d1, h1, w1 }, { 3 }, "int64"),
                                indices({ 1, 2, 3 }, { 3 }, "int64") }, cell)
                            emit(reduced_op, { cell, reduce_axes }, reduced, { { "keepdims", 0 } })
                            emit("Unsqueeze", { reduced, expand_axes }, expanded)
                            width_parts[#width_parts + 1] = expanded
                        end
                        local width_row
                        if #width_parts == 1 then
                            width_row = width_parts[1]
                        else
                            width_row = { name = output.name .. "_width_" .. od .. "_" .. oh }
                            emit("Concat", width_parts, width_row, { { "axis", 3 } })
                        end
                        height_parts[#height_parts + 1] = width_row
                    end
                    local height_row
                    if #height_parts == 1 then
                        height_row = height_parts[1]
                    else
                        height_row = { name = output.name .. "_height_" .. od }
                        emit("Concat", height_parts, height_row, { { "axis", 2 } })
                    end
                    depth_parts[#depth_parts + 1] = height_row
                end
                local assembled
                if #depth_parts == 1 then
                    assembled = depth_parts[1]
                else
                    assembled = { name = output.name .. "_assembled" }
                    emit("Concat", depth_parts, assembled, { { "axis", 1 } })
                end
                emit("Identity", { assembled }, output)
            end
        elseif kind == "unfold1d" then
            local source, width, step, padding, dilation = arg(1), args[2], args[3], args[4], args[5]
            assert(#source.shape == 3, "ONNX unfold1d expects [batch, time, channels]")
            local windows = output.shape[2]
            assert(windows > 0, "ONNX unfold1d requires positive output windows")
            local working = source
            if padding > 0 then
                local padded = { name = output.name .. "_padded" }
                emit("Pad", { source, indices({ 0, padding, 0, 0, padding, 0 }, { 6 }, "int64"),
                    scalar(0, output.dtype) }, padded)
                working = padded
            end
            local parts = {}
            for tap = 0, width - 1 do
                local slice = { name = output.name .. "_slice_" .. tap }
                local expanded = { name = output.name .. "_expanded_" .. tap }
                emit("Slice", { working, indices({ tap * dilation }, { 1 }, "int64"),
                    indices({ tap * dilation + windows * step }, { 1 }, "int64"),
                    indices({ 1 }, { 1 }, "int64"), indices({ step }, { 1 }, "int64") }, slice)
                emit("Unsqueeze", { slice, indices({ 2 }, { 1 }, "int64") }, expanded)
                parts[#parts + 1] = expanded
            end
            local stacked
            if #parts == 1 then
                stacked = parts[1]
            else
                stacked = { name = output.name .. "_stacked" }
                emit("Concat", parts, stacked, { { "axis", 2 } })
            end
            emit("Identity", { stacked }, output)
        elseif kind == "unfold2d" then
            local source = math_arg(1, output.dtype)
            local kh, kw, sh, sw, ph, pw, dh, dw =
                args[2], args[3], args[4], args[5], args[6], args[7], args[8], args[9]
            assert(#source.shape == 4, "ONNX unfold2d expects [batch, height, width, channels]")
            local out_h, out_w = output.shape[2], output.shape[3]
            assert(out_h > 0 and out_w > 0, "ONNX unfold2d requires positive output spatial extents")
            local working = source
            if ph > 0 or pw > 0 then
                local padded = { name = output.name .. "_padded" }
                local pads = indices({ 0, ph, pw, 0, 0, ph, pw, 0 }, { 8 }, "int64")
                emit("Pad", { source, pads, scalar(0, output.dtype) }, padded)
                working = padded
            end
            local kernel_rows = {}
            for ky = 0, kh - 1 do
                local parts = {}
                for kx = 0, kw - 1 do
                    local slice, expanded = { name = output.name .. "_slice_" .. ky .. "_" .. kx },
                        { name = output.name .. "_slice_expanded_" .. ky .. "_" .. kx }
                    emit("Slice", { working,
                        indices({ ky * dh, kx * dw }, { 2 }, "int64"),
                        indices({ ky * dh + out_h * sh, kx * dw + out_w * sw }, { 2 }, "int64"),
                        indices({ 1, 2 }, { 2 }, "int64"), indices({ sh, sw }, { 2 }, "int64") }, slice)
                    emit("Unsqueeze", { slice, indices({ 3 }, { 1 }, "int64") }, expanded)
                    parts[#parts + 1] = expanded
                end
                local row
                if #parts == 1 then
                    row = parts[1]
                else
                    row = { name = output.name .. "_columns_" .. ky }
                    emit("Concat", parts, row, { { "axis", 3 } })
                end
                local row_expanded = { name = output.name .. "_row_" .. ky }
                emit("Unsqueeze", { row, indices({ 3 }, { 1 }, "int64") }, row_expanded)
                kernel_rows[#kernel_rows + 1] = row_expanded
            end
            local stacked
            if #kernel_rows == 1 then
                stacked = kernel_rows[1]
            else
                stacked = { name = output.name .. "_stacked" }
                emit("Concat", kernel_rows, stacked, { { "axis", 3 } })
            end
            emit("Identity", { stacked }, output)
        elseif kind == "fold2d" then
            local source = math_arg(1, output.dtype)
            local height, width, sh, sw, ph, pw, dh, dw =
                args[2], args[3], args[4], args[5], args[6], args[7], args[8], args[9]
            assert(#source.shape == 6, "ONNX fold2d expects rank-6 patches")
            local batch, out_h, out_w, kh, kw, channels = unpack(source.shape)
            local spatial = height * width
            assert(out_h > 0 and out_w > 0 and spatial > 0,
                "ONNX fold2d requires positive spatial extents")
            local positions = out_h * out_w
            local target = { name = output.name .. "_target" }
            emit("Expand", { scalar(0, output.dtype),
                indices({ batch, channels, spatial + 1 }, { 3 }, "int64") }, target)
            local current = target
            for ky = 0, kh - 1 do
                for kx = 0, kw - 1 do
                    local slice = { name = output.name .. "_slice_" .. ky .. "_" .. kx }
                    local flat = { name = output.name .. "_flat_" .. ky .. "_" .. kx }
                    local transposed = { name = output.name .. "_transposed_" .. ky .. "_" .. kx }
                    emit("Slice", { source, indices({ ky, kx }, { 2 }, "int64"),
                        indices({ ky + 1, kx + 1 }, { 2 }, "int64"),
                        indices({ 3, 4 }, { 2 }, "int64") }, slice)
                    emit("Reshape", { slice, indices({ batch, positions, channels }, { 3 }, "int64") }, flat)
                    emit("Transpose", { flat }, transposed, { { "perm", { 0, 2, 1 } } })
                    local index_values = {}
                    for oh = 0, out_h - 1 do
                        local h = oh * sh + ky * dh - ph
                        for ow = 0, out_w - 1 do
                            local w = ow * sw + kx * dw - pw
                            local valid = h >= 0 and h < height and w >= 0 and w < width
                            index_values[#index_values + 1] = valid and (h * width + w) or spatial
                        end
                    end
                    local index_base = initializer(tensor.new_indices(index_values, { 1, 1, positions }, { dtype = "int64" }))
                    local index_expanded = { name = output.name .. "_index_" .. ky .. "_" .. kx }
                    local next_target = { name = output.name .. "_target_" .. ky .. "_" .. kx }
                    emit("Expand", { index_base, indices({ batch, channels, positions }, { 3 }, "int64") }, index_expanded)
                    emit("ScatterElements", { current, index_expanded, transposed }, next_target,
                        { { "axis", 2 }, { "reduction", "add" } })
                    current = next_target
                end
            end
            local trimmed = { name = output.name .. "_trimmed" }
            local transposed = { name = output.name .. "_transposed" }
            emit("Slice", { current, indices({ 0 }, { 1 }, "int64"), indices({ spatial }, { 1 }, "int64"),
                indices({ 2 }, { 1 }, "int64") }, trimmed)
            emit("Transpose", { trimmed }, transposed, { { "perm", { 0, 2, 1 } } })
            emit("Reshape", { transposed, indices({ batch, height, width, channels }, { 4 }, "int64") }, output)
        elseif kind == "unfold3d" then
            local source = arg(1)
            local kernel, stride, padding, dilation = args[2], args[3], args[4], args[5]
            assert(#source.shape == 5, "ONNX unfold3d expects [batch, depth, height, width, channels]")
            local out_d, out_h, out_w = output.shape[2], output.shape[3], output.shape[4]
            assert(out_d > 0 and out_h > 0 and out_w > 0,
                "ONNX unfold3d requires positive output spatial extents")
            local working = source
            if padding[1] > 0 or padding[2] > 0 or padding[3] > 0 then
                local padded = { name = output.name .. "_padded" }
                local pd, ph, pw = padding[1], padding[2], padding[3]
                emit("Pad", { source, indices({ 0, pd, ph, pw, 0, 0, pd, ph, pw, 0 }, { 10 }, "int64"),
                    scalar(0, output.dtype) }, padded)
                working = padded
            end
            local depth_parts = {}
            for id = 0, kernel[1] - 1 do
                local height_parts = {}
                for ih = 0, kernel[2] - 1 do
                    local width_parts = {}
                    for iw = 0, kernel[3] - 1 do
                        local slice = { name = output.name .. "_slice_" .. id .. "_" .. ih .. "_" .. iw }
                        local expanded = { name = output.name .. "_expanded_" .. id .. "_" .. ih .. "_" .. iw }
                        emit("Slice", { working,
                            indices({ id * dilation[1], ih * dilation[2], iw * dilation[3] }, { 3 }, "int64"),
                            indices({ id * dilation[1] + out_d * stride[1],
                                ih * dilation[2] + out_h * stride[2],
                                iw * dilation[3] + out_w * stride[3] }, { 3 }, "int64"),
                            indices({ 1, 2, 3 }, { 3 }, "int64"),
                            indices({ stride[1], stride[2], stride[3] }, { 3 }, "int64") }, slice)
                        emit("Unsqueeze", { slice, indices({ 4 }, { 1 }, "int64") }, expanded)
                        width_parts[#width_parts + 1] = expanded
                    end
                    local width_row
                    if #width_parts == 1 then
                        width_row = width_parts[1]
                    else
                        width_row = { name = output.name .. "_kw_" .. id .. "_" .. ih }
                        emit("Concat", width_parts, width_row, { { "axis", 4 } })
                    end
                    local expanded_h = { name = output.name .. "_expanded_h_" .. id .. "_" .. ih }
                    emit("Unsqueeze", { width_row, indices({ 4 }, { 1 }, "int64") }, expanded_h)
                    height_parts[#height_parts + 1] = expanded_h
                end
                local height_row
                if #height_parts == 1 then
                    height_row = height_parts[1]
                else
                    height_row = { name = output.name .. "_kh_" .. id }
                    emit("Concat", height_parts, height_row, { { "axis", 4 } })
                end
                local expanded_d = { name = output.name .. "_expanded_d_" .. id }
                emit("Unsqueeze", { height_row, indices({ 4 }, { 1 }, "int64") }, expanded_d)
                depth_parts[#depth_parts + 1] = expanded_d
            end
            local stacked
            if #depth_parts == 1 then
                stacked = depth_parts[1]
            else
                stacked = { name = output.name .. "_stacked" }
                emit("Concat", depth_parts, stacked, { { "axis", 4 } })
            end
            emit("Identity", { stacked }, output)
        elseif kind == "fold3d" then
            local source = arg(1)
            local spatial_shape, stride, padding, dilation = args[2], args[3], args[4], args[5]
            assert(#source.shape == 8, "ONNX fold3d expects rank-8 patches")
            local batch, patch_d, patch_h, patch_w = source.shape[1], source.shape[2], source.shape[3], source.shape[4]
            local kd, kh, kw, channels = source.shape[5], source.shape[6], source.shape[7], source.shape[8]
            local depth, height, width = spatial_shape[2], spatial_shape[3], spatial_shape[4]
            local spatial = depth * height * width
            local positions = patch_d * patch_h * patch_w
            assert(positions > 0 and spatial > 0, "ONNX fold3d requires positive spatial extents")
            local target = { name = output.name .. "_target" }
            emit("Expand", { scalar(0, output.dtype),
                indices({ batch, channels, spatial + 1 }, { 3 }, "int64") }, target)
            local current = target
            for id = 0, kd - 1 do
                for ih = 0, kh - 1 do
                    for iw = 0, kw - 1 do
                        local slice = { name = output.name .. "_slice_" .. id .. "_" .. ih .. "_" .. iw }
                        local flat = { name = output.name .. "_flat_" .. id .. "_" .. ih .. "_" .. iw }
                        local transposed = { name = output.name .. "_transposed_" .. id .. "_" .. ih .. "_" .. iw }
                        emit("Slice", { source, indices({ id, ih, iw }, { 3 }, "int64"),
                            indices({ id + 1, ih + 1, iw + 1 }, { 3 }, "int64"),
                            indices({ 4, 5, 6 }, { 3 }, "int64") }, slice)
                        emit("Reshape", { slice, indices({ batch, positions, channels }, { 3 }, "int64") }, flat)
                        emit("Transpose", { flat }, transposed, { { "perm", { 0, 2, 1 } } })
                        local index_values = {}
                        for od = 0, patch_d - 1 do
                            local z = od * stride[1] + id * dilation[1] - padding[1]
                            for oh = 0, patch_h - 1 do
                                local y = oh * stride[2] + ih * dilation[2] - padding[2]
                                for ow = 0, patch_w - 1 do
                                    local x = ow * stride[3] + iw * dilation[3] - padding[3]
                                    local valid = z >= 0 and z < depth and y >= 0 and y < height
                                        and x >= 0 and x < width
                                    index_values[#index_values + 1] = valid
                                        and ((z * height + y) * width + x) or spatial
                                end
                            end
                        end
                        local index_base = initializer(tensor.new_indices(index_values, { 1, 1, positions }, { dtype = "int64" }))
                        local index_expanded = { name = output.name .. "_index_" .. id .. "_" .. ih .. "_" .. iw }
                        local next_target = { name = output.name .. "_target_" .. id .. "_" .. ih .. "_" .. iw }
                        emit("Expand", { index_base, indices({ batch, channels, positions }, { 3 }, "int64") }, index_expanded)
                        emit("ScatterElements", { current, index_expanded, transposed }, next_target,
                            { { "axis", 2 }, { "reduction", "add" } })
                        current = next_target
                    end
                end
            end
            local trimmed = { name = output.name .. "_trimmed" }
            local transposed = { name = output.name .. "_transposed" }
            emit("Slice", { current, indices({ 0 }, { 1 }, "int64"), indices({ spatial }, { 1 }, "int64"),
                indices({ 2 }, { 1 }, "int64") }, trimmed)
            emit("Transpose", { trimmed }, transposed, { { "perm", { 0, 2, 1 } } })
            emit("Reshape", { transposed, indices({ batch, depth, height, width, channels }, { 5 }, "int64") }, output)
    end
end

return spatial
