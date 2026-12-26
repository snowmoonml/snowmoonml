-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Multi-rank context-parallel Llama training-step benchmark. Each rank holds a
-- contiguous time shard and runs ring attention over peer key/value blocks.
-- Usage: luajit benchmarks/stage4/context_parallel.lua cuda ID_PATH RANK SIZE

local sm = require("snowmoon")
local now = require("benchmarks.clock")
local llama = require("examples.llama.llama_model")
local distributed = sm.distributed

local action = arg[1]
assert(action == "cuda", "context parallel benchmark requires cuda")
local path, rank, size = arg[2], assert(tonumber(arg[3])), assert(tonumber(arg[4]))
assert(size >= 1 and rank >= 0 and rank < size, "invalid rank arguments")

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
local cp = group:context_parallel({ mode = "ring" })

local config = {
    model_type = "llama", vocab_size = 32, hidden_size = 16, num_attention_heads = 2,
    num_key_value_heads = 1, head_dim = 8, intermediate_size = 32, num_hidden_layers = 2,
    max_position_embeddings = 8192, context = 8192, rms_norm_eps = 1e-5, rope_theta = 10000,
    tie_word_embeddings = false, dtype = "float32", seed = 23,
}
local model = llama.new(llama.config_from_hf(config), "cuda")
local replica = group:replicate(model)
local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.001 })

local contexts = {}
for value in (os.getenv("SNOWMOON_CP_CONTEXTS") or "1024,2048"):gmatch("[^,]+") do
    contexts[#contexts + 1] = assert(tonumber(value))
end

local function median(values)
    local copy = {}
    for index, value in ipairs(values) do copy[index] = value end
    table.sort(copy)
    return copy[math.floor((#copy + 1) / 2)]
end

local function make_ids(context, offset)
    local values = {}
    for index = 1, context do values[index] = ((index * 7 + offset) % config.vocab_size) + 1 end
    return sm.indices(values, { 1, context }, { device = "cuda", dtype = "int64" })
end

for _, context in ipairs(contexts) do
    assert(context % size == 0, "context must be divisible by the context parallel world size")
    local local_time = math.floor(context / size)
    local start, stop = rank * local_time + 1, (rank + 1) * local_time
    local ids = make_ids(context, 3)
    local labels = make_ids(context, 11)
    local local_ids = sm.no_grad(function() return ids:slice(2, start, stop):contiguous() end)
    local local_labels = sm.no_grad(function() return labels:slice(2, start, stop):contiguous() end)

    local function step(update)
        optimizer:zero_grad()
        local logits = model(local_ids, { context_parallel = cp })
        local loss = sm.nn.cross_entropy(logits:reshape({ local_time, config.vocab_size }),
            local_labels:reshape({ local_time }))
        loss:backward()
        replica:sync_gradients()
        if update then optimizer:step() end
        return loss
    end

    step(false)
    sm.cuda.synchronize()
    local samples = {}
    local loss_value
    for sample = 1, 3 do
        sm.cuda.synchronize()
        local started = now()
        local loss = step(true)
        sm.cuda.synchronize()
        samples[sample] = now() - started
        loss_value = loss:get()
        assert(loss_value == loss_value and math.abs(loss_value) < math.huge, "non-finite CP loss")
    end
    local local_score_bytes = 4 * config.num_attention_heads * local_time * local_time
    local dense_score_bytes = 4 * config.num_attention_heads * local_time * context
    print(("STAGE4 context_parallel rank=%d/%d context=%d local_time=%d hidden=%d layers=%d step_ms=%.3f loss=%.7f local_score_bytes=%d dense_cp_score_bytes=%d mode=ring")
        :format(rank, size, context, local_time, config.hidden_size, config.num_hidden_layers,
            median(samples), loss_value, local_score_bytes, dense_score_bytes))
end

group:close()
