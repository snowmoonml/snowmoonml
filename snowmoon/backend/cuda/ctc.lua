-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local memory = require("snowmoon.core.memory")

local declarations = [[
typedef unsigned long long ctc_index;
typedef struct {
    const float *logits, *upstream;
    float *output;
    const ctc_index *samples, *labels, *skip, *heads, *links, *first, *last, *row_offsets;
    double *probabilities, *alpha, *beta, *losses, *derivatives;
    unsigned int *status;
    ctc_index batch, time, classes, batch_stride, time_stride, class_stride;
} ctc_args;
]]
ffi.cdef(declarations)

local double = { bytes = ffi.sizeof("double"), pointer = ffi.typeof("double *") }
local status_type = { bytes = ffi.sizeof("unsigned int"), pointer = ffi.typeof("unsigned int *") }
local ctc = {}
local split_alignment = os.getenv("SNOWMOON_CTC_CUDA_SPLIT") == "1"
local packed_alignment = os.getenv("SNOWMOON_CTC_CUDA_PACKED") == "1"
local launch

local function enqueue(name, count, args, output, owner)
    if not launch then launch = compiler.specialized_enqueue(declarations .. require("snowmoon.backend.cuda.ctc_source")) end
    return launch(name, count, args, output, owner)
end

local function pack(plan, packed)
    local samples, labels, skip, heads, links = {}, {}, {}, {}, {}
    local first, last = {}, {}
    local alpha = 0
    for batch, frames in ipairs(plan.frames) do
        local sequence, flags = plan.labels[batch], plan.skip[batch]
        local states, base, head = #sequence, #labels, #heads
        samples[#samples + 1], samples[#samples + 2] = frames, states
        samples[#samples + 1], samples[#samples + 2] = base, alpha
        local frame_base = #first
        samples[#samples + 1] = frame_base
        alpha = alpha + frames * states
        local low, high = math.max(1, states - 1), math.min(2, states)
        for frame = 1, frames do
            first[frame_base + frames - frame + 1], last[frame_base + frame] = low - 1, high - 1
            low = math.max(1, low - (flags[low] and 2 or 1))
            high = math.min(states, high + (flags[high + 2] and 2 or 1))
        end
        for slot, label in ipairs(sequence) do
            labels[base + slot], skip[base + slot] = label, flags[slot] and 1 or 0
        end
        for class = 1, plan.classes do heads[head + class] = states end
        for slot = states, 1, -1 do
            local class = head + sequence[slot] + 1
            links[base + slot], heads[class] = heads[class], slot - 1
        end
    end
    local row_offsets = {}
    if packed then
        local size = 0
        for frame, low in ipairs(first) do
            row_offsets[frame] = size + 2
            size = size + last[frame] - low + 1 + 4
        end
        if size < alpha then
            alpha = size
        else
            row_offsets = {}
        end
    end
    local device = compiler.metadata(samples, labels, skip, heads, links, first, last, row_offsets)
    plan.metadata = device
    plan.labels_at, plan.skip_at = #samples, #samples + #labels
    plan.heads_at, plan.links_at = plan.skip_at + #skip, plan.skip_at + #skip + #heads
    plan.first_at, plan.last_at = plan.links_at + #links, plan.links_at + #links + #first
    plan.rows_at = #row_offsets > 0 and plan.last_at + #last or nil
    return alpha, #labels
end

local function arguments(plan, output)
    local metadata = plan.metadata
    return ffi.new("ctc_args[1]", {{
        output = output.buffer.data, samples = metadata, labels = metadata + plan.labels_at,
        skip = metadata + plan.skip_at, heads = metadata + plan.heads_at, links = metadata + plan.links_at,
        first = metadata + plan.first_at, last = metadata + plan.last_at,
        row_offsets = plan.rows_at and metadata + plan.rows_at or nil,
        batch = #plan.frames, time = plan.time, classes = plan.classes, derivatives = plan.derivatives,
    }})
end

local function forward(output, plan, input, tracked)
    local batch, time, classes = #plan.frames, plan.time, plan.classes
    local split = tracked and split_alignment and batch * 2 <= 65535
    local alpha_size, states = pack(plan, split and packed_alignment)
    if tracked then plan.derivatives = memory.allocate(batch * time * classes, double, "cuda") end
    local scratch = {
        probabilities = memory.allocate(batch * time * classes, double, "cuda"),
        alpha = memory.allocate(alpha_size, double, "cuda"),
        beta = tracked and memory.allocate(split and alpha_size or 3 * states, double, "cuda") or nil,
        losses = memory.allocate(batch, double, "cuda"),
        status = memory.allocate(1, status_type, "cuda"),
    }
    memory.zero(scratch.status, "cuda", status_type.bytes)
    local args = arguments(plan, output)
    local params = args[0]
    params.logits = input.buffer.data and input.buffer.data + input.offset
    params.batch_stride, params.time_stride, params.class_stride = unpack(input.strides)
    for field, buffer in pairs(scratch) do params[field] = buffer end
    local keep = { input, plan, scratch }
    if time > 0 then enqueue("ctc_log_probs", batch * time, args, output, keep) end
    if split then
        enqueue("ctc_split_align", 2 * batch * compiler.block_threads, args, output, keep)
        if time > 0 then enqueue("ctc_posteriors", batch * time * classes, args, output, keep) end
    else
        enqueue("ctc_align", batch * compiler.block_threads, args, output, keep)
    end
    enqueue("ctc_finish", 1, args, output, keep)
    local status = ffi.new("unsigned int[1]")
    memory.copy(status, "cpu", scratch.status, "cuda", status_type.bytes)
    local flag = tonumber(status[0])
    assert(flag % 2 == 0, "CTC logits contain NaN or positive infinity")
    assert(flag % 4 < 2, "CTC frame has no finite logits")
    assert(flag == 0, "CTC has no finite alignment")
end

function ctc.forward(output, plan, inputs)
    forward(output, plan, inputs[1], false)
end

function ctc.forward_tracked(output, plan, inputs)
    forward(output, plan, inputs[1], true)
end

function ctc.gradient(output, plan, upstream)
    if output.count == 0 then return end
    local args = arguments(plan, output)
    args[0].upstream = upstream.buffer.data + upstream.offset
    enqueue("ctc_grad", output.count, args, output, { upstream, plan })
end

return ctc
