-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local device = arg[1] or "cpu"
local lora = sm.nn.lora

local function value(values, shape)
    return sm.tensor(values, shape, { device = device })
end

local function projection()
    return sm.nn.Linear(2, 2, { weight = value({ 1, 2, 3, 4 }, { 2, 2 }):requires_grad_(), bias = false })
end

local function pair()
    local left = projection()
    local right = sm.nn.Linear(2, 2, { weight = left.weight, bias = true })
    return sm.nn.Module(function(self, input) return self.left(input) + self.right(input) end)
        :register_module("left", left):register_module("right", right)
end

local function factors(layer, a, b)
    sm.no_grad(function()
        layer.lora.a:copy_(value(a, { 1, 2 }))
        layer.lora.b:copy_(value(b, { 2, 1 }))
    end)
end

local function gradients()
    local layer = projection()
    local original = layer.weight
    local x = value({ 2, 3 }, { 1, 1, 2 }):requires_grad_()
    layer(x):sum():backward()
    assert(original.grad and original:requires_grad())
    assert(lora.attach(layer, { rank = 1, alpha = 2, seed = 23 }) == layer)
    assert(layer.weight == original and not original:requires_grad() and original.grad == nil)
    check.tensor(layer(x), { 1, 1, 2 }, { 8, 18 }, 0)
    x:zero_grad()
    layer(x):sum():backward()
    check.tensor(layer.lora.a.grad, { 1, 2 }, { 0, 0 }, 0)
    assert(layer.lora.b.grad and original.grad == nil)
    layer.lora.a:zero_grad()
    layer.lora.b:zero_grad()
    x:zero_grad()

    factors(layer, { 1, 2 }, { 0.5, -1 })
    local y = layer(x)
    check.tensor(y, { 1, 1, 2 }, { 16, 2 }, 0)
    sm.no_grad(function()
        local corrected = original + value({ 1, 2, -2, -4 }, { 2, 2 })
        check.tensor(x:matmul(corrected:transpose(1, 2)), { 1, 1, 2 }, { 16, 2 }, 0)
    end)
    y:sum():backward()
    check.tensor(x.grad, { 1, 1, 2 }, { 3, 4 }, 0)
    check.tensor(layer.lora.a.grad, { 1, 2 }, { -2, -3 }, 0)
    check.tensor(layer.lora.b.grad, { 2, 1 }, { 16, 16 }, 0)
    assert(original.grad == nil and #lora.parameters(layer) == 2)
end

local function training()
    local model = pair()
    check.fails("unknown LoRA target", function()
        lora.attach(model, { rank = 1, targets = { "left", "missing" } })
    end)
    assert(model.left.lora == nil and model.left.weight:requires_grad() and model.right.bias:requires_grad())
    local shared = model.left.weight
    lora.attach(model, { rank = 1, seed = 19, targets = { "left" } })
    assert(model.right.lora == nil and model.right.weight == shared and model.left.weight == shared)
    assert(not model.right.bias:requires_grad())
    check.fails("already has LoRA adapters", function() lora.attach(model, { rank = 1, targets = "all-linear" }) end)
    local input = value({ 1, 0, 0, 1, 1, 1 }, { 3, 2 })
    local expected = value({ 3, 7, 6, 10, 9, 17 }, { 3, 2 })
    local optimizer = sm.optim.AdamW(lora.parameters(model), { lr = 0.065, weight_decay = 0 })
    local first
    for _ = 1, 110 do
        local loss = sm.nn.mse_loss(model(input), expected)
        first = first or loss:get()
        loss:backward()
        optimizer:step()
        optimizer:zero_grad()
    end
    assert(first > 1 and sm.nn.mse_loss(model(input), expected):get() < 1e-3)
    check.tensor(shared, { 2, 2 }, { 1, 2, 3, 4 }, 0)
    check.tensor(model.right.bias, { 2 }, { 0, 0 }, 0)
    assert(shared.grad == nil and model.right.bias.grad == nil)
end

local function checkpoints(path, malformed)
    local source = pair():eval()
    local generator = sm.random.generator(17)
    lora.attach(source, { rank = 1, alpha = 2, dropout = 0.5, seed = 17, generator = generator, targets = "all-linear" })
    assert(#lora.parameters(source) == 4)
    factors(source.left, { 1, 0 }, { 1, 2 })
    factors(source.right, { 0, 1 }, { 2, -1 })
    local input = value({ 1, 1 }, { 1, 2 })
    check.tensor(source(input), { 1, 2 }, { 12, 16 }, 0)
    check.tensor(source:call({ training = false }, input), { 1, 2 }, { 12, 16 }, 0)
    local initial_rng = generator:state_dict()
    assert(initial_rng.block_low == 0)
    source:train()
    local varied = false
    for _ = 1, 8 do
        if source(input):get(1, 1) ~= 12 then varied = true end
    end
    assert(varied, "LoRA dropout never changed the training output")
    assert(generator:state_dict().block_low > 0)
    generator:load_state_dict(initial_rng)
    local initial = source(input):reshape({ 2 }):to_table()
    generator:load_state_dict(initial_rng)
    check.tensor(source(input), { 1, 2 }, initial, 0)
    source:eval()

    sm.checkpoint.save_adapter(path, source)
    check.fails("already exists", function() sm.checkpoint.save_adapter(path, source) end)
    local saved, metadata = sm.checkpoint.read_tensors(path)
    local count = 0
    for _ in pairs(saved) do count = count + 1 end
    assert(count == 4 and saved["left.lora.a"] and saved["right.lora.b"] and saved["left.weight"] == nil)
    assert(metadata.rank == "1" and metadata.alpha == "2" and metadata.dropout == "0.5")
    local fresh = pair():eval()
    assert(sm.checkpoint.load_adapter(path, fresh) == fresh and fresh.left.weight == fresh.right.weight)
    check.tensor(fresh(input), { 1, 2 }, { 12, 16 }, 0)
    local same = fresh.left.lora.a
    factors(fresh.left, { 0, 0 }, { 0, 0 })
    sm.checkpoint.load_adapter(path, fresh)
    assert(fresh.left.lora.a == same)
    check.tensor(fresh(input), { 1, 2 }, { 12, 16 }, 0)

    saved["left.lora.a"] = value({ 9, 9 }, { 1, 2 })
    saved["right.lora.b"] = value({ 0, 0 }, { 1, 2 })
    sm.checkpoint.write_tensors(malformed, saved, { metadata = metadata })
    check.fails("shape mismatch", function() sm.checkpoint.load_adapter(malformed, fresh) end)
    check.tensor(fresh.left.lora.a, { 1, 2 }, { 1, 0 }, 0)
    local untouched = pair()
    check.fails("shape mismatch", function() sm.checkpoint.load_adapter(malformed, untouched) end)
    assert(untouched.left.lora == nil and untouched.left.weight:requires_grad())
end

do
    local function bf_model()
        local layer = sm.nn.Linear(2, 2, { weight = value({ 1, 2, 3, 4 }, { 2, 2 }):requires_grad_(), bias = false })
        return lora.attach(layer, { rank = 1, seed = 17 })
    end
    local bf, ref = bf_model(), bf_model()
    local raw = value({ 1, 2, 3, 4 }, { 2, 2 }):cast("bfloat16")
    local bf_input = raw:requires_grad_()
    local output = bf(bf_input)
    assert(output:dtype() == "bfloat16")
    local ref_input = raw:detach():cast("float32"):requires_grad_()
    local ref_output = ref(ref_input):cast("bfloat16")
    assert((output:cast("float32") - ref_output:cast("float32")):abs():max():get() == 0)
    output:cast("float32"):sum():backward()
    ref_output:cast("float32"):sum():backward()
    assert(bf_input.grad and bf_input.grad:dtype() == "float32" and bf_input.grad:isfinite():all():get())
    assert((bf_input.grad - ref_input.grad):abs():max():get() <= 1e-5)
end

do
    local model = projection()
    lora.attach(model, { rank = 1, seed = 17, dtype = "bfloat16" })
    assert(model.lora.a:dtype() == "bfloat16" and model.lora.b:dtype() == "bfloat16")
    local x = value({ 2, 3 }, { 1, 1, 2 })
    local y = model(x)
    assert(y:dtype() == "float32")
    local bf_x = x:cast("bfloat16"):requires_grad_()
    local bf_y = model(bf_x)
    assert(bf_y:dtype() == "bfloat16" and bf_y:isfinite():all():get())
    bf_y:cast("float32"):sum():backward()
    assert(bf_x.grad:dtype() == "float32" and model.lora.a.grad:dtype() == "float32")
    local path = os.tmpname() .. ".safetensors"
    sm.checkpoint.save_adapter(path, model)
    local fresh = projection()
    sm.checkpoint.load_adapter(path, fresh)
    assert(fresh.lora.a:dtype() == "bfloat16" and fresh.lora.b:dtype() == "bfloat16")
    os.remove(path)
    check.fails("dtype must be float32 or bfloat16", function()
        lora.attach(projection(), { rank = 1, seed = 17, dtype = "float64" })
    end)
end

do
    local layer = projection()
    lora.attach(layer, { rank = 1, alpha = 2, seed = 23 })
    factors(layer, { 1, 2 }, { 0.5, -1 })
    local input = value({ 2, 3 }, { 1, 1, 2 })
    local before = layer(input)
    check.tensor(before, { 1, 1, 2 }, { 16, 2 }, 0)
    assert(lora.merge(layer) == layer and layer.lora.merged == true)
    check.tensor(layer.weight, { 2, 2 }, { 2, 4, 1, 0 }, 0)
    check.tensor(layer(input), { 1, 1, 2 }, { 16, 2 }, 0)
    check.fails("already merged", function() lora.merge(layer) end)
    local merged_path = os.tmpname() .. ".safetensors"
    sm.checkpoint.save_adapter(merged_path, layer)
    check.fails("cannot restore LoRA adapters while merged", function()
        sm.checkpoint.load_adapter(merged_path, layer)
    end)
    os.remove(merged_path)
    assert(lora.unmerge(layer) == layer and layer.lora.merged == false)
    check.tensor(layer.weight, { 2, 2 }, { 1, 2, 3, 4 }, 0)
    check.tensor(layer(input), { 1, 1, 2 }, { 16, 2 }, 0)
    check.fails("is not merged", function() lora.unmerge(layer) end)

    local shared = pair()
    lora.attach(shared, { rank = 1, alpha = 2, seed = 17, targets = "all-linear" })
    factors(shared.left, { 1, 2 }, { 0.5, -1 })
    factors(shared.right, { -1, 1 }, { 1, 2 })
    local shared_input = value({ 2, 3, -1, 1, 2, 0 }, { 3, 2 })
    local shared_before = shared(shared_input)
    check.fails("shared target weights", function() lora.merge(shared) end)
    assert(shared.left.lora.merged == false and shared.right.lora.merged == false)
    assert((shared(shared_input) - shared_before):abs():max():get() == 0)
    check.tensor(shared.left.weight, { 2, 2 }, { 1, 2, 3, 4 }, 0)

    local bf_weight = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 },
        { device = device, dtype = "bfloat16" }):requires_grad_()
    local bf_layer = sm.nn.Linear(2, 2, { weight = bf_weight, bias = false })
    lora.attach(bf_layer, { rank = 1, alpha = 2, seed = 19, dtype = "bfloat16" })
    sm.no_grad(function()
        bf_layer.lora.a:copy_(sm.tensor({ 1, 2 }, { 1, 2 },
            { device = device, dtype = "bfloat16" }))
        bf_layer.lora.b:copy_(sm.tensor({ 0.5, -1 }, { 2, 1 },
            { device = device, dtype = "bfloat16" }))
    end)
    local bf_input = sm.tensor({ 2, 3 }, { 1, 1, 2 },
        { device = device, dtype = "bfloat16" })
    local bf_before = bf_layer(bf_input)
    lora.merge(bf_layer)
    local bf_merged = bf_layer(bf_input)
    assert((bf_merged:cast("float32") - bf_before:cast("float32")):abs():max():get() <= 0.05)
    lora.unmerge(bf_layer)
    local bf_after = bf_layer(bf_input)
    assert((bf_after:cast("float32") - bf_before:cast("float32")):abs():max():get() <= 0.05)
end

local base = os.tmpname()
local path, malformed = base .. ".safetensors", base .. ".bad.safetensors"
local ok, err = pcall(function()
    gradients()
    training()
    checkpoints(path, malformed)
end)
os.remove(path)
os.remove(malformed)
os.remove(base)
assert(ok, err)
print("PASS " .. device .. " LoRA targeting, frozen weights, analytic gradients, training, and adapter checkpoints")
