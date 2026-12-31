-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local kernels = require("snowmoon.backend.cuda.kernels")
local layout = require("snowmoon.core.layout")
local runtime = require("snowmoon.backend.cuda.runtime")

local declarations = [[
typedef struct {
    const unsigned short *q, *k, *v;
    void *output;
    sm_index key_stride, value_stride;
    int queries, keys, offset, heads, heads_per_group;
    float scale;
} sm_cached_prefill;
]]
ffi.cdef(declarations)

local prefill = {}
local launches, bf16_launches = {}, {}
local head_width, heads_per_group = 128, 4
-- The 64-key tile uses 32 KiB of static shared memory and loads on Ada.
local configurations = {
    [89] = { key_step = 64, max_keys = 32768, max_queries = 4096 },
    [90] = { key_step = 128, max_keys = 16384, max_queries = 512 },
}

local function cache_layout(input)
    local strides, shape = input.strides, input.shape
    return strides[4] == 1 and strides[3] == head_width
        and strides[2] >= shape[3] * head_width and strides[2] % 2 == 0 and input.offset % 2 == 0
        and (shape[1] == 1 or strides[1] == shape[2] * strides[2])
end

function prefill.supported(query, key, value, queries, offset)
    local keys = key.shape[3]
    local compatible = queries >= 64 and keys >= 512
        and keys == queries + offset and keys <= 32768
        and query.shape[3] == heads_per_group * queries and query.shape[4] == head_width
        and value.shape[4] == head_width and query.buffer.dtype == "bfloat16"
        and key.buffer.dtype == "bfloat16" and value.buffer.dtype == "bfloat16"
        and layout.is_contiguous(query) and cache_layout(key) and cache_layout(value)
        and query.shape[1] * query.shape[2] * heads_per_group * math.ceil(queries / 64) <= 65535
    if not compatible then return false end
    local config = configurations[runtime.load().capability]
    return config ~= nil and keys <= config.max_keys and queries <= config.max_queries
end

local function sector_aligned(input)
    return input.strides[2] % 8 == 0 and ffi.cast("uintptr_t", input.buffer.data + input.offset) % 16 == 0
end

function prefill.forward(output, plan, inputs, key_step, matrix_loads)
    local capability = runtime.load().capability
    if matrix_loads == nil then matrix_loads = capability == 89 end
    local query, key, value = unpack(inputs)
    local pipelined = key_step == nil and capability == 89 and matrix_loads
        and sector_aligned(key) and sector_aligned(value)
    -- Two 32-key buffers fit in the same shared memory as one 64-key buffer.
    key_step = pipelined and 32 or key_step or configurations[capability].key_step
    local launch_key = pipelined and "pipelined" or (matrix_loads and -key_step or key_step)
    local output_bf16 = output.buffer.dtype == "bfloat16"
    local variants = output_bf16 and bf16_launches or launches
    local heads = query.shape[2] * heads_per_group
    local blocks = query.shape[1] * heads * math.ceil(plan.queries / 64)
    local args = ffi.new("sm_cached_prefill[1]", {{
        q = query.buffer.data + query.offset, k = key.buffer.data + key.offset, v = value.buffer.data + value.offset,
        output = output.buffer.data, key_stride = key.strides[2], value_stride = value.strides[2],
        queries = plan.queries, keys = key.shape[3], offset = plan.offset,
        heads = heads, heads_per_group = heads_per_group, scale = 1 / plan.divisor,
    }})
    if not variants[launch_key] then
        local mma = require("snowmoon.backend.cuda.attention_mma_source")
        local source = require("snowmoon.backend.cuda.cached_prefill_source")
        local tile = ("constexpr int key_step = %d;\n"):format(key_step)
        local defines = matrix_loads and "#define SNOWMOON_PREFILL_MATRIX_LOADS\n" or ""
        if pipelined then defines = defines .. "#define SNOWMOON_PREFILL_ASYNC\n" end
        if output_bf16 then defines = defines .. "#define SNOWMOON_PREFILL_BF16_OUTPUT\n" end
        variants[launch_key] = compiler.specialized_enqueue(
            kernels.attention_preamble .. declarations .. defines .. mma(head_width) .. tile .. source)
    end
    local kernel = plan.queries % 64 == 0 and key.shape[3] % 16 == 0
        and "sm_cached_prefill_forward" or "sm_cached_prefill_tail"
    if output_bf16 then kernel = kernel .. "_bf16" end
    variants[launch_key](kernel, blocks * compiler.block_threads, args, output, inputs)
end

return prefill
