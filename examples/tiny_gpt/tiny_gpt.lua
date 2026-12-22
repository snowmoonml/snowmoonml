-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local shakespeare = require("examples.tiny_gpt.shakespeare_data")
local TinyGPT = require("examples.tiny_gpt.tiny_gpt_model")
local checkpoint = require("examples.training_checkpoint")

local path = arg[1] or "build/tiny-shakespeare.txt"
local steps = tonumber(arg[2] or "128")
local device = arg[3] or "cpu"
local checkpoint_path, resume_path = arg[4], arg[5]
assert(steps and steps >= 1 and steps % 1 == 0, "steps must be a positive integer")
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")

local data = shakespeare(path)
local context, width, heads, batch_size = 32, 32, 4, 4
local model = TinyGPT(data.vocabulary, context, width, heads, device)
local parameters = model:parameters()
local parameter_count = 0
for _, parameter in ipairs(parameters) do
    parameter_count = parameter_count + parameter:numel()
end
local optimizer = sm.optim.AdamW(parameters, { lr = 0.003 })
local completed = 0
if resume_path and resume_path ~= "" then completed = checkpoint.load(resume_path, parameters, optimizer) end
assert(completed < steps, "checkpoint is already at or beyond the requested step count")
local train_batch = data:batches("train", batch_size, context, 9137, device, completed)
local validation_seed = 1433
local validation_batches = tonumber(os.getenv("GPT_VALIDATION_BATCHES") or "32")
assert(validation_batches and validation_batches >= 1 and validation_batches % 1 == 0,
    "GPT_VALIDATION_BATCHES must be a positive integer")

local function loss(inputs, targets)
    local count = targets:numel()
    return sm.nn.cross_entropy(model(inputs):reshape({ count, data.vocabulary }), targets:reshape({ count }))
end

local function validation()
    local next_batch = data:batches("validation", batch_size, context, validation_seed, device)
    local sum = 0
    for _ = 1, validation_batches do
        sum = sum + loss(next_batch()):get()
    end
    return sum / validation_batches
end

local function bigram_validation()
    local score = data:bigram()
    local next_batch = data:batches("validation", batch_size, context, validation_seed)
    local sum = 0
    for _ = 1, validation_batches do
        local inputs, targets = next_batch()
        for row = 1, batch_size do
            for column = 1, context do
                sum = sum + score(inputs:get(row, column), targets:get(row, column))
            end
        end
    end
    return sum / (batch_size * context * validation_batches)
end

io.stdout:setvbuf("line")
print(("Tiny GPT | %s | %d parameters | %d-byte train / %d-byte validation | %d byte tokens")
    :format(device, parameter_count, data.training_bytes, data.validation_bytes, data.vocabulary))
local initial = sm.no_grad(validation)
assert(initial >= 0 and initial < math.huge, "initial validation loss became non-finite")
print(("Step %d/%d | held-out loss %.4f nats/character"):format(completed, steps, initial))
print(("Validation | %d batches | %d target positions | seed %d")
    :format(validation_batches, validation_batches * batch_size * context, validation_seed))
print(("Training-split bigram | held-out loss %.4f nats/character"):format(bigram_validation()))

local start = os.clock()
local interval = math.max(1, math.ceil(steps / 4))
local sum, batches, final = 0, 0, initial
for step = completed + 1, steps do
    optimizer:zero_grad()
    local objective = loss(train_batch())
    local value = objective:get()
    assert(value >= 0 and value < math.huge, "training loss became non-finite")
    objective:backward()
    optimizer:step()
    sum, batches = sum + value, batches + 1
    if step % interval == 0 or step == steps then
        final = sm.no_grad(validation)
        assert(final >= 0 and final < math.huge, "validation loss became non-finite")
        print(("Step %d/%d | mean train loss %.4f | held-out loss %.4f"):format(step, steps, sum / batches, final))
        if checkpoint_path and checkpoint_path ~= "" then checkpoint.save(checkpoint_path, parameters, optimizer, step) end
        sum, batches = 0, 0
    end
end

print(("Held-out loss %.4f → %.4f nats/character | perplexity %.2f | %d training positions | %.2f CPU seconds")
    :format(initial, final, math.exp(final), (steps - completed) * batch_size * context, os.clock() - start))
