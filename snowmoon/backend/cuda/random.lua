-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local dtype = require("snowmoon.core.dtype")
local check = require("snowmoon.backend.cuda.index_check")

local function uniform(output, low, high, position, normal)
    local args = ffi.new("sm_random[1]", {{
        output = output.buffer.data, count = output.count, offset = position,
        key_low = low, key_high = high,
    }})
    local name = normal and "sm_randn_kernel" or "sm_rand_kernel"
    compiler.enqueue(name, math.ceil(output.count / 4), args, output)
end

local function integers(output, low, high, position, first, width)
    local args = ffi.new("sm_random_integer[1]", {{
        output = output.buffer.data, count = output.count, offset = position,
        key_low = low, key_high = high, first = first, width = width, threshold = (0ULL - width) % width,
        index64 = output.buffer.dtype == "int64" and 1 or 0,
    }})
    compiler.enqueue("sm_randint_kernel", output.count, args, output)
end

local function draw_distribution(kernel, output, low, high, position, input, shape, strides, width, stride, samples, message)
    local status = check.allocate_status()
    local args = ffi.new("sm_random_distribution[1]", {{
        output = output.buffer.data, count = output.count, input = input.buffer.data + input.offset,
        offset = position, rank = #shape, width = width, stride = stride, samples = samples,
        key_low = low, key_high = high, input_type = dtype.resolve(input.buffer.dtype).copy_code,
        index64 = output.buffer.dtype == "int64" and 1 or 0, invalid = status,
    }})
    local metadata
    if #shape <= 8 then
        compiler.pack_metadata(args[0].inline_metadata, shape, strides)
    else
        metadata = compiler.metadata(shape, strides)
        args[0].metadata = metadata
    end
    compiler.enqueue(kernel, output.count, args, output, { input, metadata, status })
    check.verify(status, kernel, message)
end

local function bernoulli(output, low, high, position, input)
    draw_distribution("sm_bernoulli_kernel", output, low, high, position, input, input.shape, input.strides,
        0, 0, 1, "bernoulli probabilities must be finite and in [0, 1]")
end

local function categorical(output, low, high, position, input, plan, samples)
    draw_distribution("sm_categorical_kernel", output, low, high, position, input, plan.shape, plan.output_strides,
        plan.reduction_count, plan.reduction_strides[1], samples,
        "categorical weights must be finite, non-negative, and have positive total weight per distribution")
end

return { uniform = uniform, integers = integers, bernoulli = bernoulli, categorical = categorical }
