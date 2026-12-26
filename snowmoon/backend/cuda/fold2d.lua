-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local dtype = require("snowmoon.core.dtype")
local memory = require("snowmoon.core.memory")

return function(output, plan, inputs)
    if output.count == 0 then return end
    local patches = inputs[1]
    if patches.count == 0 then
        local bytes = require("snowmoon.core.dtype").resolve(output.buffer.dtype).bytes
        return memory.zero(output.buffer.data, "cuda", output.count * bytes)
    end
    local _, in_h, in_w, kernel_h, kernel_w, channels = unpack(patches.shape)
    local _, height, width = unpack(output.shape)
    local args = ffi.new("sm_fold2d[1]", {{
        output = output.buffer.data, patches = patches.buffer.data + patches.offset,
        count = output.count, height = height, width = width, channels = channels,
        in_h = in_h, in_w = in_w, kernel_h = kernel_h, kernel_w = kernel_w,
        stride_h = plan.stride_h, stride_w = plan.stride_w, pad_h = plan.pad_h, pad_w = plan.pad_w,
        dilation_h = plan.dilation_h, dilation_w = plan.dilation_w,
        input_type = dtype.resolve(patches.buffer.dtype).copy_code,
        float64 = output.buffer.dtype == "float64" and 1 or 0,
    }})
    compiler.pack_metadata(args[0].patch_strides, patches.strides)
    compiler.enqueue("sm_fold2d_kernel", output.count, args, output, inputs)
end
