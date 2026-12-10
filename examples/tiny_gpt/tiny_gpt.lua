local sm = require("snowmoon")
local shakespeare = require("examples.tiny_gpt.shakespeare_data")
local TinyGPT = require("examples.tiny_gpt.tiny_gpt_model")

local path = arg[1] or "build/tiny-shakespeare.txt"
local steps = tonumber(arg[2] or "128")
local device = arg[3] or "cpu"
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
local train_batch = data:batches("train", batch_size, context, 9137, device)

local function loss(inputs, targets)
    local count = targets:numel()
    return sm.nn.cross_entropy(model(inputs):reshape({ count, data.vocabulary }), targets:reshape({ count }))
end

local function validation()
    local next_batch = data:batches("validation", batch_size, context, 1433, device)
    local sum, batches = 0, 8
    for _ = 1, batches do
        sum = sum + loss(next_batch()):get()
    end
    return sum / batches
end

io.stdout:setvbuf("line")
print(("Tiny GPT | %s | %d parameters | %d-byte train / %d-byte validation | %d byte tokens")
    :format(device, parameter_count, data.training_bytes, data.validation_bytes, data.vocabulary))
local initial = sm.no_grad(validation)
assert(initial >= 0 and initial < math.huge, "initial validation loss became non-finite")
print(("Step 0/%d | held-out loss %.4f nats/character"):format(steps, initial))

local start = os.clock()
local interval = math.max(1, math.ceil(steps / 4))
local sum, batches = 0, 0
for step = 1, steps do
    optimizer:zero_grad()
    local objective = loss(train_batch())
    local value = objective:get()
    assert(value >= 0 and value < math.huge, "training loss became non-finite")
    objective:backward()
    optimizer:step()
    sum, batches = sum + value, batches + 1
    if step % interval == 0 or step == steps then
        print(("Step %d/%d | mean train loss %.4f"):format(step, steps, sum / batches))
        sum, batches = 0, 0
    end
end

local final = sm.no_grad(validation)
assert(final >= 0 and final < math.huge, "final validation loss became non-finite")
print(("Held-out loss %.4f → %.4f nats/character | perplexity %.2f | %d training positions | %.2f CPU seconds")
    :format(initial, final, math.exp(final), steps * batch_size * context, os.clock() - start))
