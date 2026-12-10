local sm = require("snowmoon")
local TinyGPT = require("examples.tiny_gpt.tiny_gpt_model")
local random = require("snowmoon.core.random")(1729)

local function tensor(rows, columns)
    local data = {}
    for i = 1, rows * columns do data[i] = random() end
    return sm.tensor(data, { rows, columns })
end

local matrix = tensor(128, 128)
local logits = tensor(64, 128)
local model = TinyGPT(65, 16, 32, 4, "cpu")
local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.003 })
local data, labels = {}, {}
for i = 1, 32 do
    data[i], labels[i] = i, i + 1
end
local inputs, targets = sm.tensor(data, { 2, 16 }), sm.tensor(labels)
local function gpt_step()
    optimizer:zero_grad()
    local loss = sm.nn.cross_entropy(model(inputs):reshape({ 32, 65 }), targets)
    local value = loss:get()
    assert(value >= 0 and value < math.huge)
    loss:backward()
    optimizer:step()
end

local baseline_path = arg[1]
local baseline, seen = {}, {}
if baseline_path and baseline_path ~= "" then
    local file = assert(io.open(baseline_path, "r"))
    for line in file:lines() do
        local name, value = line:match("^(%S+)%s+(%S+)$")
        value = tonumber(value)
        assert(name and value and value > 0 and value < math.huge and not baseline[name], "invalid baseline entry")
        baseline[name] = value
    end
    file:close()
end

local function measure(name, repetitions, operation)
    for _ = 1, 10 do operation() end
    local samples = {}
    for sample = 1, 5 do
        collectgarbage("collect")
        local start = os.clock()
        for _ = 1, repetitions do operation() end
        samples[sample] = (os.clock() - start) * 1000 / repetitions
    end
    table.sort(samples)
    local elapsed = samples[3]
    print(("%s %.6f"):format(name, elapsed))
    if baseline_path and baseline_path ~= "" then
        local expected = assert(baseline[name], "missing baseline for " .. name)
        assert(elapsed <= expected * 1.20, ("%s took %.3f ms, over 120%% of baseline %.3f ms")
            :format(name, elapsed, expected))
    end
    seen[name] = true
end

measure("matmul_128_cpu_ms", 20, function() return matrix:matmul(matrix) end)
measure("softmax_64x128_cpu_ms", 100, function() return sm.nn.softmax(logits) end)
measure("tiny_gpt_training_cpu_ms", 15, gpt_step)
for name in pairs(baseline) do assert(seen[name], "unknown baseline entry " .. name) end
