-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Multi-rank context-parallel Llama training-step benchmark. Each rank holds a
-- contiguous or zigzag time shard and runs ring block attention or all-gather
-- attention over peer key/value blocks. Usage: luajit benchmarks/stage4/context_parallel.lua cuda ID_PATH RANK SIZE

local sm = require("snowmoon")
local now = require("benchmarks.clock")
local llama = require("examples.llama.llama_model")
local distributed = sm.distributed
local nccl = require("snowmoon.backend.cuda.nccl")

local action = arg[1]
assert(action == "cuda", "context parallel benchmark requires cuda")
local path, rank, size = arg[2], assert(tonumber(arg[3])), assert(tonumber(arg[4]))
assert(path and size >= 1 and size % 1 == 0 and rank >= 0 and rank < size and rank % 1 == 0,
    "invalid rendezvous path or rank arguments")

local function count_option(name, default, minimum)
    local value = os.getenv(name)
    if not value then return default end
    local count = tonumber(value)
    assert(count and count >= minimum and count <= 1000 and count % 1 == 0, "invalid " .. name)
    return count
end

local warmup = count_option("SNOWMOON_CP_WARMUP", 3, 1)
local updates = count_option("SNOWMOON_CP_UPDATES", 15, 3)
local wait_ms, wait_calls = 0, 0
local start_group = nccl.init
nccl.init = function(...)
    local comm = start_group(...)
    for _, name in ipairs({ "wait", "ring_exchange" }) do
        local operation = comm[name]
        comm[name] = function(self, ...)
            local started = now()
            operation(self, ...)
            wait_ms = wait_ms + now() - started
            wait_calls = wait_calls + 1
        end
    end
    return comm
end

local id
if rank == 0 then
    id = distributed.unique_id()
    local file = assert(io.open(path .. ".tmp", "wb"))
    assert(file:write(id))
    assert(file:close())
    assert(os.rename(path .. ".tmp", path))
else
    local file = assert(io.open(path, "rb"))
    id = assert(file:read("*a"))
    file:close()
end
local group = distributed.init({ id = id, rank = rank, size = size })
nccl.init = start_group
local partition = os.getenv("SNOWMOON_CP_PARTITION") or "contiguous"
assert(partition == "contiguous" or partition == "zigzag",
    "SNOWMOON_CP_PARTITION must be contiguous or zigzag")
local mode = os.getenv("SNOWMOON_CP_MODE") or "ring"
assert(mode == "ring" or mode == "all_gather", "SNOWMOON_CP_MODE must be ring or all_gather")
local cp = group:context_parallel({ mode = mode, partition = partition })

local config = {
    model_type = "llama", vocab_size = 32, hidden_size = 16, num_attention_heads = 2,
    num_key_value_heads = 1, head_dim = 8, intermediate_size = 32, num_hidden_layers = 2,
    max_position_embeddings = 8192, context = 8192, rms_norm_eps = 1e-5, rope_theta = 10000,
    tie_word_embeddings = false, dtype = "float32", seed = 23,
}
local contexts, seen = {}, {}
local lengths = os.getenv("SNOWMOON_CP_CONTEXTS") or "1024,2048"
assert(lengths:match("^%d") and lengths:match("%d$") and not lengths:find(",,", 1, true),
    "expected a comma-separated list of context lengths")
for value in lengths:gmatch("[^,]+") do
    local length = tonumber(value)
    assert(value:match("^%d+$") and length >= 1 and length <= config.context and length % size == 0
        and (partition ~= "zigzag" or length % (2 * size) == 0) and not seen[length],
        "invalid or repeated context length for partition: " .. value)
    contexts[#contexts + 1], seen[length] = length, true
end

local function median(values)
    local copy = {}
    for index, value in ipairs(values) do copy[index] = value end
    table.sort(copy)
    return copy[math.floor((#copy + 1) / 2)]
end

local function durations(values)
    local formatted = {}
    for index, value in ipairs(values) do formatted[index] = ("%.3f"):format(value) end
    return table.concat(formatted, ",")
end

local function make_ids(context, offset)
    local values = {}
    for index = 1, context do values[index] = ((index * 7 + offset) % config.vocab_size) + 1 end
    return sm.indices(values, { 1, context }, { device = "cuda", dtype = "int64" })
end

local function measure_context(context)
    collectgarbage("collect")
    sm.memory.empty_cache()
    local model = llama.new(llama.config_from_hf(config), "cuda")
    local replica = group:replicate(model)
    local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.001 })
    assert(context % size == 0, "context must be divisible by the context parallel world size")
    local local_time = math.floor(context / size)
    local start, stop = rank * local_time + 1, (rank + 1) * local_time
    local local_global_positions, selector = {}, nil
    if partition == "zigzag" then
        assert(local_time % 2 == 0, "zigzag partition requires even local time")
        local chunk = local_time / 2
        for index = 1, chunk do local_global_positions[#local_global_positions + 1] = rank * chunk + index end
        local high = (2 * size - 1 - rank) * chunk + 1
        for index = 1, chunk do local_global_positions[#local_global_positions + 1] = high + index - 1 end
        selector = sm.indices(local_global_positions, { local_time },
            { device = "cuda", dtype = "int64" })
    else
        for position = start, stop do local_global_positions[#local_global_positions + 1] = position end
    end
    local ids = make_ids(context, 3)
    local labels = make_ids(context, 11)
    local local_ids, local_labels
    if selector ~= nil then
        local_ids = sm.no_grad(function() return sm.index_select(ids, 2, selector):contiguous() end)
        local_labels = sm.no_grad(function() return sm.index_select(labels, 2, selector):contiguous() end)
    else
        local_ids = sm.no_grad(function() return ids:slice(2, start, stop):contiguous() end)
        local_labels = sm.no_grad(function() return labels:slice(2, start, stop):contiguous() end)
    end
    local local_positions = sm.indices(local_global_positions, { 1, local_time },
        { device = "cuda", dtype = "int64" })

    local function step()
        optimizer:zero_grad()
        local logits = model(local_ids, { context_parallel = cp, position_ids = local_positions })
        local loss = sm.nn.cross_entropy(logits:reshape({ local_time, config.vocab_size }),
            local_labels:reshape({ local_time }))
        loss:backward()
        replica:sync_gradients()
        optimizer:step()
        return loss
    end

    for _ = 1, warmup do step() end
    sm.cuda.synchronize()
    local memory_before = sm.memory.stats("cuda")
    sm.memory.reset_peak("cuda")
    local samples, waits = {}, {}
    local loss_value
    local calls = 0
    for sample = 1, updates do
        sm.cuda.synchronize()
        local started = now()
        wait_ms, wait_calls = 0, 0
        local loss = step()
        sm.cuda.synchronize()
        samples[sample] = now() - started
        waits[sample] = wait_ms
        calls = calls + wait_calls
        loss_value = loss:get()
        assert(loss_value == loss_value and math.abs(loss_value) < math.huge, "non-finite CP loss")
    end
    local memory = sm.memory.stats("cuda")
    local dense_score_bytes = 4 * config.num_attention_heads * local_time * context
    local query_time, key_time = local_time, context
    if mode == "ring" then
        key_time = local_time
    elseif partition == "zigzag" then
        query_time = context
    end
    local local_score_bytes = 4 * config.num_attention_heads * query_time * key_time
    print(("STAGE4 context_parallel rank=%d/%d context=%d local_time=%d hidden=%d layers=%d step_ms=%.3f loss=%.7f"
        .. " local_score_bytes=%d dense_cp_score_bytes=%d mode=%s partition=%s"
        .. " cuda_allocated_before=%d cuda_reserved_before=%d cuda_peak_allocated=%d cuda_peak_reserved=%d"
        .. " warmup_updates=%d measured_updates=%d collective_wait_ms=%.3f collective_wait_calls=%d"
        .. " step_samples_ms=%s wait_samples_ms=%s")
        :format(rank, size, context, local_time, config.hidden_size, config.num_hidden_layers,
            median(samples), loss_value, local_score_bytes, dense_score_bytes, mode, partition,
            memory_before.allocated_bytes, memory_before.reserved_bytes, memory.peak_allocated_bytes,
            memory.peak_reserved_bytes, warmup, updates, median(waits), calls,
            durations(samples), durations(waits)))
end

for _, context in ipairs(contexts) do
    measure_context(context)
end

group:close()
