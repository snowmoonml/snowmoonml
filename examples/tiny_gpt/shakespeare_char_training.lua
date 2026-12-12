local sm = require("snowmoon")
local random = require("snowmoon.core.random")
local model_from = require("examples.tiny_gpt.shakespeare_char_model")
local checkpoint = require("examples.training_checkpoint")

local methods = {}
local train_seed, dropout_seed, validation_seed = 1337, 1339, 1433

local function learning_rate(step)
    if step < 100 then return 1e-3 * (step + 1) / 101 end
    return 1e-4 + 9e-4 * 0.5 * (1 + math.cos(math.pi * (step - 100) / 4900))
end

local function objective(model, inputs, targets, draw)
    return sm.nn.cross_entropy(model(inputs, draw), targets:reshape({ targets:numel() }))
end

local function train_microbatch(run, observe)
    local inputs, targets = run.training()
    if observe then observe(inputs, targets) end
    local loss = objective(run.model, inputs, targets, run.dropout_draw) / run.accumulation
    local value = loss:get()
    assert(value >= 0 and value < math.huge, "non-finite training loss")
    loss:backward()
    return value
end

local function validate_microbatch(model, draw)
    return objective(model, draw()):get()
end

local function run_cpu(fn, ...)
    return fn(...)
end

local function clip_gradients(parameters)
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

function methods:update(observe)
    for _, optimizer in ipairs(self.optimizers) do optimizer:zero_grad() end
    local mean = 0
    for _ = 1, self.accumulation do
        mean = mean + self.microbatch_scope(train_microbatch, self, observe)
    end
    local norm = sm.no_grad(clip_gradients, self.parameters)
    local lr = learning_rate(self.step)
    for _, optimizer in ipairs(self.optimizers) do optimizer:step(lr) end
    self.step, self.position = self.step + 1, self.position + self.accumulation
    return mean, norm, lr
end

function methods:validation(batches)
    local draw = self.data:batches("validation", self.microbatch, self.config.context, validation_seed, self.device)
    local count = batches * self.accumulation
    return sm.no_grad(function()
        local total = 0
        for _ = 1, count do total = total + self.microbatch_scope(validate_microbatch, self.model, draw) end
        assert(total >= 0 and total < math.huge, "non-finite validation loss")
        return total / count
    end)
end

function methods:save(path)
    checkpoint.save_grouped(path, self.optimizers, self.recipe, self.step, self.position, self.dropout_state())
end

function methods:load(path, updates)
    local step, position, rng = checkpoint.load_grouped(path, self.optimizers, self.recipe, function(saved, batches, state)
        assert(saved < updates, "checkpoint is already at or beyond the requested step count")
        assert(batches == saved * self.accumulation, "checkpoint data position mismatch")
        random(state)
    end)
    self.step, self.position = step, position
    self.dropout_draw, self.dropout_state = random(rng)
    self.training = self.data:batches("train", self.microbatch, self.config.context, train_seed, self.device, position)
end

return function(data, config, device, batch, microbatch)
    local model = model_from(data.vocabulary, config, device)
    local parameters, decay, no_decay, count = model:parameters(), {}, {}, 0
    for _, parameter in ipairs(parameters) do
        local group = #parameter:shape() >= 2 and decay or no_decay
        group[#group + 1] = parameter
        count = count + parameter:numel()
    end
    local dropout_draw, dropout_state = random(dropout_seed)
    local recipe = table.concat({ "shakespeare-char-v1", data:fingerprint(), config.layers, config.width,
        config.heads, config.context, config.seed or 1337, ("%.17g"):format(config.dropout), batch, microbatch }, " ")
    return setmetatable({
        data = data, config = config, device = device, microbatch = microbatch, accumulation = batch / microbatch,
        -- Return finished microbatch buffers to the CUDA pool before the next graph allocates.
        microbatch_scope = device == "cuda" and sm.memory.scope or run_cpu,
        model = model, parameters = parameters, parameter_count = count,
        optimizers = { sm.optim.AdamW(decay, { beta2 = 0.99, weight_decay = 0.1 }),
            sm.optim.AdamW(no_decay, { beta2 = 0.99, weight_decay = 0 }) },
        recipe = recipe, step = 0, position = 0, dropout_draw = dropout_draw, dropout_state = dropout_state,
        training = data:batches("train", microbatch, config.context, train_seed, device),
    }, { __index = methods })
end
