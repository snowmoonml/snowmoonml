local sm = require("snowmoon")

local device, total, output, resume = arg[1], tonumber(arg[2]), arg[3], arg[4]
assert(device == "cpu" or device == "cuda", "expected cpu or cuda")
assert(total and total % 1 == 0 and total > 0 and output, "expected an update target and output path")

local function silu_forward(_, x)
    local gate = 1 / (1 + (-x):exp())
    return x * gate, { x = x, gate = gate }
end

local silu = sm.register_op("consumer::silu", {
    forward = { cpu = silu_forward, cuda = silu_forward },
    backward = function(saved, dy)
        return dy * (saved.gate + saved.x * saved.gate * (1 - saved.gate))
    end,
})

local batch_size, examples, width = 4, 12, 8
local function batch(position, evaluation)
    local values, labels, ids = {}, {}, {}
    for i = 1, batch_size do
        local cursor = position + i - 1
        local id = evaluation and (examples + i) or ((5 * cursor + math.floor(cursor / examples)) % examples + 1)
        local label = id % 2 + 1
        values[#values + 1] = (2 * label - 3) * (1 + id / 16)
        values[#values + 1] = (id % 5 - 2) / 2
        labels[i], ids[i] = label, id
    end
    return sm.tensor(values, { batch_size, 2 }, { device = device }),
        sm.tensor(labels, nil, { device = device }), ids
end

local input = sm.nn.Linear(2, width, 107, device)
local head = sm.nn.Linear(width, 2, 109, device)
local run = { update = 0, position = 0, dropout = sm.random.generator(1337), optimizers = {
    sm.optim.AdamW({ input.weight, head.weight }, { weight_decay = 0.01 }),
    sm.optim.AdamW({ input.bias, head.bias }, { weight_decay = 0 }),
} }

local progress = {}
function progress:state_dict()
    return { update = run.update, position = run.position }
end

function progress:prepare_load_state_dict(state)
    local update, position = state.update, state.position
    assert(type(update) == "number" and update >= 0 and update % 1 == 0 and update < total
        and position == batch_size * update, "invalid fixture resume position")
    return function() run.update, run.position = update, position end
end

local components = {
    input_weight = input.weight, input_bias = input.bias,
    head_weight = head.weight, head_bias = head.bias,
    weights_optimizer = run.optimizers[1], biases_optimizer = run.optimizers[2],
    dropout = run.dropout, progress = progress,
}

if resume then
    sm.checkpoint.load(resume, components)
    sm.checkpoint.save(output .. ".loaded", components)
end

local function evaluate()
    local features, targets = batch(0, true)
    local logits = head(silu(input(features)))
    return sm.nn.cross_entropy(logits, targets):get()
end

while run.update < total do
    local update = run.update + 1
    local features, targets, ids = batch(run.position)
    local mask = sm.rand({ batch_size, width }, run.dropout, { device = device }):lt(0.75)
    local logits = head(silu(input(features)) * (mask / 0.75))
    local loss = sm.nn.cross_entropy(logits, targets)
    local rate = update <= 11 and (0.003 * update) or 0.02
    for _, optimizer in ipairs(run.optimizers) do optimizer:zero_grad() end
    loss:backward()
    for _, optimizer in ipairs(run.optimizers) do optimizer:step(rate) end
    run.update, run.position = update, run.position + batch_size

    local flat, bits = mask:to("cpu"):reshape({ mask:numel() }), {}
    for i = 1, flat:numel() do bits[i] = flat:get(i) == 0 and "0" or "1" end
    print(("%d %s %s %a %a"):format(update, table.concat(ids, ","), table.concat(bits), rate, loss:get()))
end

local loss = sm.no_grad(evaluate)
assert(loss >= 0 and loss < math.huge, "non-finite evaluation loss")
print(("%s | held-out loss %.6f"):format(device, loss))
sm.checkpoint.save(output, components)
