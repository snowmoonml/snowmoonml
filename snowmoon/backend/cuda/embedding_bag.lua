-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local index_check = require("snowmoon.backend.cuda.index_check")
local indexed = require("snowmoon.backend.cuda.indexed")
local memory = require("snowmoon.core.memory")

local index = { bytes = ffi.sizeof("sm_index"), pointer = ffi.typeof("sm_index *") }
local float = { bytes = ffi.sizeof("float"), pointer = ffi.typeof("float *") }
local backend = {}

local function pointer(state)
    local data = state.buffer.data
    if data ~= nil then return data + state.offset end
end

local function arguments(plan, inputs)
    local weight, ids, offsets, samples = unpack(inputs)
    return ffi.new("sm_embedding_bag[1]", {{
        weight = pointer(weight), ids = pointer(ids), offsets = pointer(offsets),
        samples = samples and pointer(samples), sample_stride = samples and samples.strides[1] or 0,
        bags = plan.bags, tokens = ids.count, width = plan.width, classes = plan.classes,
        id_stride = ids.strides[1], offset_stride = offsets.strides[1],
        weight_row_stride = weight.strides[1], weight_column_stride = weight.strides[2],
        id64 = ids.buffer.dtype == "int64" and 1 or 0, offset64 = offsets.buffer.dtype == "int64" and 1 or 0,
        mean = plan.mean and 1 or 0, zero_padding = plan.zero_padding and 1 or 0,
        float64 = weight.buffer.dtype == "float64" and 1 or 0,
    }})
end

function backend.forward(output, plan, inputs)
    local args = arguments(plan, inputs)
    local status = index_check.allocate_status()
    args[0].output, args[0].invalid = output.buffer.data, status
    compiler.enqueue("sm_embedding_bag_forward", math.max(output.count, 1), args, output, { inputs, status })
    local code = index_check.read(status)
    assert(code % 2 == 0, "EmbeddingBag offsets must be nondecreasing, start at 0 and end at the number of IDs")
    assert(code == 0, "EmbeddingBag ID out of range")
end

function backend.backward(weight_grad, sample_grad, plan, inputs, gradient)
    local indices = inputs[2]
    local count = indices.count
    local bags, scales
    if count > 0 then
        if weight_grad then
            bags = memory.allocate(count, index, "cuda")
            if plan.mean or inputs[4] then scales = memory.allocate(count, float, "cuda") end
        end
        local args = arguments(plan, inputs)
        args[0].token_bags, args[0].token_scales = bags, scales
        args[0].sample_gradient = sample_grad and sample_grad.buffer.data
        args[0].gradient = pointer(gradient)
        args[0].grad_row_stride, args[0].grad_column_stride = unpack(gradient.strides)
        compiler.enqueue("sm_embedding_bag_backward_prepare", plan.bags, args, weight_grad or sample_grad,
            { inputs, gradient, bags, scales, sample_grad })
    end
    if weight_grad then indexed.backward(weight_grad, plan, indices, gradient, bags, scales) end
end


local function layout_arguments(plan, ids, offsets, token_bags, token_scales, one_based)
    return ffi.new("sm_embedding_bag[1]", {{
        token_bags = token_bags and ffi.cast("sm_index *", token_bags.buffer.data) or nil,
        token_scales = token_scales and token_scales.buffer.data or nil,
        ids = pointer(ids), offsets = pointer(offsets),
        bags = plan.bags, tokens = ids.count,
        id_stride = ids.strides[1], offset_stride = offsets.strides[1],
        id64 = ids.buffer.dtype == "int64" and 1 or 0,
        offset64 = offsets.buffer.dtype == "int64" and 1 or 0,
        mean = plan.mean and 1 or 0, zero_padding = plan.zero_padding and 1 or 0,
        one_based = one_based and 1 or 0,
    }})
end

function backend.layout_tokens(output, plan, inputs)
    local ids, offsets = inputs[1], inputs[2]
    if output.count == 0 then return end
    local args = layout_arguments(plan, ids, offsets, output, nil, true)
    compiler.enqueue("sm_embedding_bag_backward_prepare", plan.bags, args, output, { ids, offsets })
end

function backend.layout_scales(output, plan, inputs)
    local ids, offsets = inputs[1], inputs[2]
    if output.count == 0 then return end
    local args = layout_arguments(plan, ids, offsets, nil, output, false)
    compiler.enqueue("sm_embedding_bag_backward_prepare", plan.bags, args, output, { ids, offsets })
end

return backend
