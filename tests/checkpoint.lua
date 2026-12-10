local sm = require("snowmoon")
local check = require("tests.check")
local speech_checkpoint = require("examples.asr.asr_checkpoint")
local training_checkpoint = require("examples.training_checkpoint")
local TinyGPT = require("examples.tiny_gpt.tiny_gpt_model")
local shakespeare = require("examples.tiny_gpt.shakespeare_data")
local device = arg[1] or "cpu"

local path = os.tmpname()
local corpus = os.tmpname()
local function on_device(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype })
end

local function restore()
    local source = on_device({ 1, 2, 3, 4 }, { 1, 4 })
    speech_checkpoint.save(path, { source })
    local wrong_shape = on_device({ 0, 0, 0, 0 }, { 2, 2 })
    check.fails("shape mismatch", function() speech_checkpoint.load(path, { wrong_shape }) end)
    check.tensor(wrong_shape, { 2, 2 }, { 0, 0, 0, 0 })

    local damaged = on_device({ 0 / 0, math.huge, 0, 0 }, { 1, 4 })
    speech_checkpoint.load(path, { damaged })
    check.tensor(damaged, { 1, 4 }, { 1, 2, 3, 4 })

    speech_checkpoint.save(path, { source, source })
    local first = on_device({ 9, 9, 9, 9 }, { 1, 4 })
    check.fails("shape mismatch", function() speech_checkpoint.load(path, { first, wrong_shape }) end)
    check.tensor(first, { 1, 4 }, { 9, 9, 9, 9 })

    local data = on_device({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, "bfloat16")
    local view = data:transpose(1, 2)
    view:copy_(data:reshape({ 3, 2 }))
    check.tensor(view:to("cpu"), { 3, 2 }, { 1, 2, 3, 4, 5, 6 })
    assert(data:version() == 1 and view:version() == 1)
end

local function run(model, optimizer, data, first, last)
    local batches = data:batches("train", 2, 3, 9137, device, first)
    local losses = {}
    for step = first + 1, last do
        local inputs, targets = batches()
        optimizer:zero_grad()
        local loss = sm.nn.cross_entropy(model(inputs):reshape({ 6, data.vocabulary }), targets:reshape({ 6 }))
        losses[step] = loss:get()
        loss:backward()
        optimizer:step()
    end
    return losses
end

local function same_tensor(a, b)
    local left, right = a:to("cpu"):reshape({ a:numel() }), b:to("cpu"):reshape({ b:numel() })
    local tolerance = device == "cpu" and 0 or 2e-6
    for i = 1, left:numel() do assert(math.abs(left:get(i) - right:get(i)) <= tolerance, "resume tensor mismatch") end
end

local function resume()
    local file = assert(io.open(corpus, "wb"))
    assert(file:write(string.rep("abcabcaabbc", 18)))
    assert(file:close())
    local data = shakespeare(corpus)
    local function fresh()
        local model = TinyGPT(data.vocabulary, 3, 4, 2, device)
        return model, sm.optim.AdamW(model:parameters(), { lr = 0.003 })
    end
    local baseline, baseline_opt = fresh()
    local losses = run(baseline, baseline_opt, data, 0, 7)
    local before, before_opt = fresh()
    run(before, before_opt, data, 0, 3)
    training_checkpoint.save(path, before:parameters(), before_opt, 3)
    local after, after_opt = fresh()
    local step = training_checkpoint.load(path, after:parameters(), after_opt)
    assert(step == 3)
    local replayed = run(after, after_opt, data, step, 7)
    for i = 4, 7 do
        assert(math.abs(losses[i] - replayed[i]) <= (device == "cpu" and 0 or 2e-6), "resume loss mismatch")
    end
    local expected, actual = baseline_opt:state_dict().states, after_opt:state_dict().states
    local actual_parameters = after:parameters()
    for i, parameter in ipairs(baseline:parameters()) do
        same_tensor(actual_parameters[i], parameter)
        assert(actual[i].step == expected[i].step and actual[i].step == 7)
        same_tensor(actual[i].first, expected[i].first)
        same_tensor(actual[i].second, expected[i].second)
    end
end

local ok, problem = pcall(function() restore(); resume() end)
os.remove(path)
os.remove(corpus)
assert(ok, problem)
print("PASS " .. device .. " checkpoint shape validation, value restore, and Tiny GPT resume parity")
