local sm = require("snowmoon")
local random = require("snowmoon.core.random")
local shakespeare = require("examples.tiny_gpt.shakespeare_data")
local model_from = require("examples.tiny_gpt.shakespeare_char_model")

local corpus = arg[1] or "build/tiny-shakespeare.txt"
local steps = assert(tonumber(arg[2] or "5000"), "expected update count")
local device = arg[3] or "cuda"
local microbatch = assert(tonumber(arg[4] or "4"), "expected microbatch size")
local eval_batches = assert(tonumber(arg[5] or "200"), "expected validation batch count")
local batch = 64
local config = { context = 256, width = 384, heads = 6, layers = 6, dropout = 0.2, seed = 1337 }
assert(steps % 1 == 0 and steps >= 1 and steps <= 5000, "expected 1–5,000 updates")
assert(microbatch % 1 == 0 and microbatch > 0 and batch % microbatch == 0, "microbatch must divide 64")
assert(eval_batches % 1 == 0 and eval_batches > 0, "validation batch count must be positive")

io.stdout:setvbuf("line")
local data = shakespeare(corpus)
local model = model_from(data.vocabulary, config, device)
local parameters, decay, no_decay, count = model:parameters(), {}, {}, 0
for _, parameter in ipairs(parameters) do
    local group = #parameter:shape() >= 2 and decay or no_decay
    group[#group + 1] = parameter
    count = count + parameter:numel()
end
local weights = sm.optim.AdamW(decay, { beta2 = 0.99, weight_decay = 0.1 })
local norms = sm.optim.AdamW(no_decay, { beta2 = 0.99, weight_decay = 0 })
local dropout_draw = random(1339)
local training = data:batches("train", microbatch, config.context, 1337, device)
local accumulation = batch / microbatch

local function learning_rate(step)
    if step < 100 then return 1e-3 * (step + 1) / 101 end
    return 1e-4 + 9e-4 * 0.5 * (1 + math.cos(math.pi * (step - 100) / 4900))
end

local function objective(inputs, targets, draw)
    return sm.nn.cross_entropy(model(inputs, draw), targets:reshape({ targets:numel() }))
end

local function held_out()
    local validation = data:batches("validation", microbatch, config.context, 1433, device)
    local count = eval_batches * accumulation
    local total = 0
    for _ = 1, count do total = total + objective(validation()):get() end
    assert(total >= 0 and total < math.huge, "non-finite validation loss")
    return total / count
end

local function clip_gradients()
    local square
    for _, parameter in ipairs(parameters) do
        local gradient = parameter.grad
        local squared = gradient * gradient
        local term = #gradient:shape() == 2 and squared:sum(2):sum() or squared:sum()
        square = square and square + term or term
    end
    local norm = math.sqrt(square:get())
    assert(norm >= 0 and norm < math.huge, "non-finite gradient norm")
    if norm > 1 then
        local ratio = 1 / (norm + 1e-6)
        for _, parameter in ipairs(parameters) do parameter.grad:mul_(ratio) end
    end
    return norm
end

print(("Shakespeare char | %s float32 | %d parameters | %d layers | width %d | context %d | batch %d (%d × %d)")
    :format(device, count, config.layers, config.width, config.context, batch, accumulation, microbatch))
print(("Validation | %d batches of %d | initial loss %.6f"):format(eval_batches, batch, sm.no_grad(held_out)))
local start, training_elapsed = os.time(), 0
for step = 1, steps do
    weights:zero_grad()
    norms:zero_grad()
    local mean = 0
    for _ = 1, accumulation do
        local inputs, targets = training()
        local loss = objective(inputs, targets, dropout_draw) / accumulation
        local value = loss:get()
        assert(value >= 0 and value < math.huge, "non-finite training loss")
        loss:backward()
        mean = mean + value
    end
    local norm = sm.no_grad(clip_gradients)
    local lr = learning_rate(step - 1)
    weights:step(lr)
    norms:step(lr)
    if step == 1 or step % 10 == 0 or step == steps then
        print(("Step %d/%d | train %.6f | grad norm %.5f | lr %.8g"):format(step, steps, mean, norm, lr))
    end
    if step % 250 == 0 or step == steps then
        training_elapsed = training_elapsed + os.difftime(os.time(), start)
        print(("Step %d | held-out loss %.6f | training wall time %ds")
            :format(step, sm.no_grad(held_out), training_elapsed))
        start = os.time()
    end
end
