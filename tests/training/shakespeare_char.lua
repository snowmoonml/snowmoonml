local data_from = require("examples.tiny_gpt.shakespeare_data")
local training = require("examples.tiny_gpt.shakespeare_char_training")

local mode, device, root = assert(arg[1]), arg[2] or "cpu", assert(arg[3])
local data = data_from(root .. "/corpus.txt")
local config = { layers = 6, width = 8, heads = 2, context = 4, dropout = 0.2 }
local function make(microbatch)
    return training(data, config, device, 4, microbatch)
end

if mode == "accumulation" then
    config.dropout = 0
    local full, split = make(4), make(1)
    local a, an = full:update()
    local b, bn = split:update()
    assert(math.abs(a - b) <= 2e-6 and math.abs(an - bn) <= 2e-5, "accumulated objective or norm mismatch")
    for i, parameter in ipairs(full.parameters) do
        local actual = split.parameters[i]
        assert((parameter.grad - actual.grad):abs():max():get() <= 2e-6, "accumulated gradient mismatch")
        assert((parameter - actual):abs():max():get() <= 2e-7, "accumulated parameter mismatch")
    end
    for i, optimizer in ipairs(full.optimizers) do
        local expected, actual = optimizer:state_dict(), split.optimizers[i]:state_dict()
        for j, state in ipairs(expected.states) do
            assert(state.step == actual.states[j].step)
            assert((state.first - actual.states[j].first):abs():max():get() <= 2e-7, "first moment mismatch")
            assert((state.second - actual.states[j].second):abs():max():get() <= 1e-8, "second moment mismatch")
        end
    end
    print("PASS " .. device .. " Shakespeare-char microbatch equivalence with dropout disabled")
    return
end

local run = make(2)
local filename = root .. "/restart.chk"
if mode == "resumed" then run:load(filename, 4) end
local function print_batch(inputs, targets)
    for _, tensor in ipairs({ inputs, targets }) do
        local host = tensor:to("cpu"):reshape({ tensor:numel() })
        for i = 1, host:numel() do io.write(host:get(i), " ") end
    end
    io.write("\n")
end
local final = mode == "first" and 2 or 4
for step = run.step + 1, final do
    local loss, norm = run:update(step > 2 and print_batch or nil)
    if step > 2 then print(("%d %.17g %.17g"):format(step, loss, norm)) end
end
run:save(mode == "first" and filename or root .. "/" .. mode .. ".chk")
