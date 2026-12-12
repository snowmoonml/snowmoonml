local ffi = require("ffi")
local data = require("examples.tiny_gpt.shakespeare_data")(assert(arg[1]))
local model = require("examples.tiny_gpt.shakespeare_char_model")
local tensor = require("snowmoon.core.tensor")
local steps, evaluations = assert(tonumber(arg[3])), assert(tonumber(arg[4]))
assert(data.vocabulary == 65, "expected the Tiny Shakespeare corpus")
local network = model(65, { layers = 6, heads = 6, width = 384, context = 256, dropout = 0 }, "cpu")
local file = assert(io.open(assert(arg[2]), "wb"))

local function write(value)
    local state = tensor.state(value)
    assert(state.offset == 0 and value:dtype() == "float32")
    assert(file:write(ffi.string(state.buffer.data, state.count * 4)))
end

for _, parameter in ipairs(network:parameters()) do write(parameter) end
for _, settings in ipairs({ { "validation", 1433, evaluations }, { "train", 1337, steps } }) do
    local next_batch = data:batches(settings[1], 64, 256, settings[2], "cpu")
    for _ = 1, settings[3] do
        local inputs, targets = next_batch()
        write(inputs)
        write(targets)
    end
end
assert(file:close())
