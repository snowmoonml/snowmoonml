-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")

local function launch(name, output, input, gradient)
    local args = ffi.new("sm_activation[1]", {{
        output = output.buffer.data,
        input = input.buffer.data + input.offset,
        gradient = gradient and gradient.buffer.data + gradient.offset or nil,
        count = output.count,
        input_bfloat16 = input.buffer.dtype == "bfloat16" and 1 or 0,
        output_bfloat16 = output.buffer.dtype == "bfloat16" and 1 or 0,
    }})
    compiler.enqueue(name, output.count, args, output, { input, gradient })
end

return {
    forward = function(output, _, inputs) launch("sm_gelu_forward", output, inputs[1]) end,
    backward = function(output, input, gradient) launch("sm_gelu_backward", output, input, gradient) end,
    forward_tanh = function(output, _, inputs) launch("sm_gelu_tanh_forward", output, inputs[1]) end,
    backward_tanh = function(output, input, gradient) launch("sm_gelu_tanh_backward", output, input, gradient) end,
}
