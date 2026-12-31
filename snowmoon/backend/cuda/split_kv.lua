-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local cuda = require("snowmoon.backend.cuda.device")
local dtype = require("snowmoon.core.dtype")
local kernels = require("snowmoon.backend.cuda.kernels")
local layout = require("snowmoon.core.layout")

local declarations = [[
typedef struct {
    const unsigned short *q, *k, *v;
    float *partial, *stats, *output;
    int keys, splits;
    sm_index k_head_stride, v_head_stride;
} sm_split_kv;
]]
ffi.cdef(declarations)

local split_kv = {}
local launch
local float32 = dtype.resolve("float32")
local head_width, heads_per_group, tile = 128, 4, 128

local function dense_head_rows(input)
    return input.strides[4] == 1 and input.strides[3] == head_width
        and input.strides[2] >= input.shape[3] * head_width
        and (input.shape[1] == 1 or input.strides[1] == input.shape[2] * input.strides[2])
end

function split_kv.supported(query, key, value, queries, offset)
    local keys = key.shape[3]
    return queries == 1 and offset == keys - 1
        and keys >= 8192 and keys <= 65536
        and query.shape[3] == heads_per_group and query.shape[4] == head_width
        and value.shape[4] == head_width and query.buffer.dtype == "bfloat16"
        and key.buffer.dtype == "bfloat16" and value.buffer.dtype == "bfloat16"
        and layout.is_contiguous(query) and dense_head_rows(key) and dense_head_rows(value)
        and query.shape[1] * query.shape[2] * math.ceil(keys / tile) <= 65535
end

function split_kv.forward(output, _, inputs)
    local query, key, value = unpack(inputs)
    local keys, groups = key.shape[3], key.shape[1] * key.shape[2]
    local splits = math.ceil(keys / tile)
    local slots = groups * heads_per_group * splits
    local partial, release_partial = cuda.allocate_scratch(slots * head_width, float32)
    local stats, release_stats = cuda.allocate_scratch(slots * 2, float32)
    local args = ffi.new("sm_split_kv[1]", {{
        q = query.buffer.data + query.offset, k = key.buffer.data + key.offset, v = value.buffer.data + value.offset,
        partial = partial, stats = stats, output = output.buffer.data,
        keys = keys, splits = splits, k_head_stride = key.strides[2], v_head_stride = value.strides[2],
    }})
    if not launch then
        local source = require("snowmoon.backend.cuda.split_kv_source")
        launch = compiler.specialized_enqueue(kernels.attention_preamble .. declarations .. source)
    end
    local owners = { inputs, partial, stats }
    launch("sm_split_kv_partials", groups * splits * compiler.block_threads, args, output, owners)
    launch("sm_split_kv_merge", groups * heads_per_group * compiler.block_threads, args, output, owners)
    release_partial()
    release_stats()
end

return split_kv
