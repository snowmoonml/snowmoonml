-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local memory = require("snowmoon.core.memory")

local path = os.getenv("SNOWMOON_CTC_LIB")
if not path or path == "" then return false end

ffi.cdef[[
double snowmoon_ctc_align_v1(size_t frames, size_t classes, size_t states,
    const double *probabilities, size_t *indices, double *work, double *derivatives);
struct snowmoon_ctc_job_v1 {
    size_t frames, classes, states;
    const double *probabilities;
    size_t *indices;
    double *work, *derivatives;
    double likelihood;
};
size_t snowmoon_ctc_worker_bytes_v1(void);
void snowmoon_ctc_align_group_v1(struct snowmoon_ctc_job_v1 *jobs, size_t count, void *workspace);
]]

local library = ffi.load(path)
local index_dtype = { bytes = ffi.sizeof("size_t"), pointer = ffi.typeof("size_t *") }
local float_dtype = { bytes = ffi.sizeof("double"), pointer = ffi.typeof("double *") }
local job_dtype = { bytes = ffi.sizeof("struct snowmoon_ctc_job_v1"),
    pointer = ffi.typeof("struct snowmoon_ctc_job_v1 *") }
local threads = tonumber(os.getenv("SNOWMOON_CTC_THREADS") or "1")
assert(threads and threads >= 1 and threads < 2^53 and threads % 1 == 0,
    "SNOWMOON_CTC_THREADS must be a positive integer")

local function workspace(frames, classes, labels, skip, derivatives)
    local states = #labels
    local indices = memory.allocate(2 * (states + frames), index_dtype, "cpu")
    for state, label in ipairs(labels) do
        indices[state - 1] = label
        indices[states + state - 1] = skip[state] and 1 or 0
    end
    local work_size = frames * states + (derivatives and (2 * states + classes) or 0)
    return indices, memory.allocate(work_size, float_dtype, "cpu")
end

local native = { threads = threads }

function native.align(probabilities, frames, classes, labels, skip, derivatives, offset)
    local indices, work = workspace(frames, classes, labels, skip, derivatives)
    return library.snowmoon_ctc_align_v1(frames, classes, #labels, probabilities, indices,
        work, derivatives and derivatives + offset)
end

function native.align_group(group, plan, derivatives, loss)
    local count, classes = #group, plan.classes
    local jobs = memory.allocate(count, job_dtype, "cpu")
    local worker_dtype = { bytes = tonumber(library.snowmoon_ctc_worker_bytes_v1()), pointer = ffi.typeof("void *") }
    local workers = memory.allocate(count - 1, worker_dtype, "cpu")
    for slot, item in ipairs(group) do
        local batch = item.batch
        local frames, labels = plan.frames[batch], plan.labels[batch]
        item.indices, item.work = workspace(frames, classes, labels, plan.skip[batch], derivatives)
        jobs[slot - 1] = { frames, classes, #labels, item.probabilities, item.indices, item.work,
            derivatives and derivatives + item.offset }
    end
    library.snowmoon_ctc_align_group_v1(jobs, count, workers)
    -- The group keeps the Lua allocation owners alive across the native call.
    for slot, item in ipairs(group) do
        local likelihood = jobs[slot - 1].likelihood
        assert(likelihood > -math.huge, "CTC has no finite alignment")
        loss = loss - likelihood * plan.scales[item.batch]
    end
    return loss
end

return native
