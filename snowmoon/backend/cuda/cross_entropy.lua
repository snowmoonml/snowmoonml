-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local index_check = require("snowmoon.backend.cuda.index_check")
local dtype = require("snowmoon.core.dtype")
local memory = require("snowmoon.core.memory")

local float32 = dtype.resolve("float32")
local cross_entropy = {}

function cross_entropy.prepare_rows(output, plan, inputs)
    local labels, mask = inputs[1], inputs[2]
    local args = ffi.new("sm_cross_entropy_targets[1]", {{
        output = output.buffer.data,
        labels = labels.buffer.data + labels.offset,
        mask = mask.buffer and (mask.buffer.data + mask.offset) or nil,
        rows = labels.count,
        label_stride = labels.strides[1],
        mask_stride = mask.buffer and mask.strides[1] or 0,
        mask_bool = mask.buffer and mask.buffer.dtype == "bool" and 1 or 0,
        ignore_index = plan.ignore_index or 0,
        has_ignore = plan.ignore_index ~= nil and 1 or 0,
        index64 = labels.buffer.dtype == "int64" and 1 or 0,
        flags = plan.flags and 1 or 0,
    }})
    compiler.enqueue("sm_cross_entropy_targets_kernel", labels.count, args, output, inputs)
end

local function arguments(output, plan, scores, labels)
    return ffi.new("sm_cross_entropy[1]", {{
        output = output.buffer.data,
        stats = plan.stats,
        scores = scores.buffer.data + scores.offset,
        labels = labels.buffer.data + labels.offset,
        rows = scores.shape[1], classes = scores.shape[2],
        index64 = labels.buffer.dtype == "int64" and 1 or 0,
        scores_bfloat16 = scores.buffer.dtype == "bfloat16" and 1 or 0,
    }})
end

function cross_entropy.forward(output, plan, inputs)
    local invalid = index_check.status(inputs[2], inputs[1].shape[2])
    plan.stats = memory.allocate(2 * output.count, float32, "cuda")
    local args = arguments(output, plan, inputs[1], inputs[2])
    args[0].invalid = invalid
    if inputs[1].shape[2] <= 128 then
        compiler.enqueue("sm_cross_entropy_rows", output.count * 32, args, output, { inputs, plan })
    else
        compiler.enqueue("sm_cross_entropy_forward", output.count, args, output, { inputs, plan })
    end
    index_check.verify(invalid, "cross_entropy target")
end

function cross_entropy.backward(output, plan, scores, labels, gradient)
    local args = arguments(output, plan, scores, labels)
    args[0].upstream = gradient.buffer.data + gradient.offset
    args[0].upstream_stride = gradient.strides[1]
    compiler.enqueue("sm_cross_entropy_backward", output.count, args, output, { scores, labels, gradient, plan })
end

return cross_entropy
