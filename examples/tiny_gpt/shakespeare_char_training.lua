local sm = require("snowmoon")
local memory = require("snowmoon.core.memory")
local random = require("snowmoon.core.random")
local model_from = require("examples.tiny_gpt.shakespeare_char_model")
local checkpoint = require("examples.training_checkpoint")
local backward = require("snowmoon.autograd.backward")
local tape = require("snowmoon.autograd.tape")

local methods = {}
local train_seed, dropout_seed, validation_seed = 1337, 1339, 1433
local backward_collections = { 1 / 3, 2 / 3 }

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
    run.backward(loss)
    return value
end

local function train_cuda_microbatch(run, observe)
    return tape.single_use(run.parameters, train_microbatch, run, observe)
end

local function validate_microbatch(model, draw)
    return objective(model, draw()):get()
end

local function run_cpu(fn, ...)
    return fn(...)
end

local function backward_cuda(loss, collect)
    backward.apply_with_collections(loss, nil, collect or memory.collect, backward_collections)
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
        mean = mean + self.microbatch_scope(self.train_microbatch, self, observe)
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

function methods:save(path, validation, replace, settings_source)
    checkpoint.save_named(path, self.optimizers, self.recipe, self.step, self.position, self.dropout_state(),
        validation, replace, settings_source)
end

function methods:save_best(path, loss, batches, replace, settings_source)
    local previous = replace ~= false and checkpoint.best_validation(path, self.recipe, batches)
    if previous and previous <= loss then return false end
    self:save(path, { loss = loss, batches = batches }, replace, settings_source)
    return true
end

local function training_batches(data, config, microbatch, device, position)
    local draw = data:batches("train", microbatch, config.context, train_seed, device, position)
    local profile = config.profile
    if profile and profile.host then return profile.host("input_staging", draw) end
    return draw
end

function methods:load(path, updates, settings_source)
    local step, position, rng = checkpoint.load_grouped(path, self.optimizers, self.recipe, function(saved, batches, state)
        assert(saved <= updates, "checkpoint is beyond the requested step count")
        assert(batches == saved * self.accumulation, "checkpoint data position mismatch")
        random(state)
    end, settings_source)
    self.step, self.position = step, position
    self.dropout_draw, self.dropout_state = random(rng)
    self.training = training_batches(self.data, self.config, self.microbatch, self.device, position)
end

return function(data, config, device, batch, microbatch)
    local train = device == "cuda" and train_cuda_microbatch or train_microbatch
    local precision = config.matmul_precision or "float32"
    assert(precision == "float32" or precision == "bfloat16", "expected float32 or bfloat16 matmul precision")
    local attention = config.attention_kernel or "eager"
    assert(attention == "eager" or attention == "tiled", "expected eager or tiled attention")
    assert(attention == "eager" or (device == "cuda" and precision == "bfloat16"),
        "tiled Shakespeare attention requires CUDA BF16 training matmuls")
    if precision == "bfloat16" then
        local cuda_matmul = require("snowmoon.backend.cuda.matmul")
        assert(device == "cuda" and cuda_matmul.supports_fast_bfloat16(),
            "BF16 matmul training requires CUDA compute capability 8.0 or newer")
        train = function(...) return sm.matmul_precision("bfloat16", train_cuda_microbatch, ...) end
    end
    local activation_precision = config.activation_precision or "float32"
    assert(activation_precision == "float32" or activation_precision == "bfloat16", "expected float32 or bfloat16 activation precision")
    if activation_precision == "bfloat16" then
        assert(device == "cuda", "BF16 activation precision requires CUDA")
        local train_step = train
        train = function(...) return sm.autocast("bfloat16", train_step, ...) end
    end
    local remat = config.remat or "off"
    assert(remat == "off" or remat == "gelu" or remat == "auto", "expected off, gelu, or auto remat mode")
    if remat ~= "off" then
        local train_step = train
        train = function(...) return sm.remat_scope(remat, train_step, ...) end
    end
    local model = model_from(data.vocabulary, config, device)
    local parameters, decay, no_decay, count = model:parameters(), {}, {}, 0
    for _, parameter in ipairs(parameters) do
        local group = #parameter:shape() >= 2 and decay or no_decay
        group[#group + 1] = parameter
        count = count + parameter:numel()
    end
    local dropout_draw, dropout_state = random(dropout_seed)
    local backpropagate = device == "cuda" and backward_cuda or backward.apply
    local recipe = table.concat({ "shakespeare-char-v1", data:fingerprint(), config.layers, config.width,
        config.heads, config.context, config.seed or 1337, ("%.17g"):format(config.dropout), batch, microbatch }, " ")
    if precision == "bfloat16" then recipe = recipe .. " bfloat16-matmul" end
    if activation_precision == "bfloat16" then recipe = recipe .. " bfloat16-activations-v1" end
    if attention == "tiled" then recipe = recipe .. " tiled-attention-row-sum-v1" end
    if remat ~= "off" then recipe = recipe .. " remat-" .. remat end
    return setmetatable({
        data = data, config = config, device = device, microbatch = microbatch, accumulation = batch / microbatch,
        compatibility = { checkpoint_format = 4, optimizer_format = 1, parameter_dtype = "float32",
            optimizer_dtype = "float32", schedule = "shakespeare-warmup-cosine-v1",
            tokenizer = data.tokenizer, split = data.split,
            sampler = { algorithm = "park-miller-random-windows-v1", train_seed = train_seed,
                validation_seed = validation_seed, dropout_seed = dropout_seed } },
        backward = config.profile and config.profile.wrap("backward", backpropagate) or backpropagate,
        train_microbatch = train,
        -- Return finished microbatch buffers to the CUDA pool before the next graph allocates.
        microbatch_scope = device == "cuda" and sm.memory.scope or run_cpu,
        model = model, parameters = parameters, parameter_count = count,
        optimizers = { sm.optim.AdamW(decay, { beta2 = 0.99, weight_decay = 0.1 }),
            sm.optim.AdamW(no_decay, { beta2 = 0.99, weight_decay = 0 }) },
        recipe = recipe, step = 0, position = 0, dropout_draw = dropout_draw, dropout_state = dropout_state,
        training = training_batches(data, config, microbatch, device),
    }, { __index = methods })
end
