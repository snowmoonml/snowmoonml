local sm = require("snowmoon")
local tensor = require("snowmoon.core.tensor")
local memory = require("snowmoon.core.memory")
local check = require("tests.check")

local function count_reads(expected, operation)
    local copy, reads = memory.copy, 0
    memory.copy = function(destination, to, source, from, ...)
        if from == "cuda" and to == "cpu" then reads = reads + 1 end
        return copy(destination, to, source, from, ...)
    end
    local ok, result = pcall(operation)
    memory.copy = copy
    assert(ok, result)
    assert(reads == expected, "unexpected CUDA index status read count")
    return result
end

local layer = sm.nn.Embedding(3, 1, 42, "cuda")
sm.no_grad(function() layer.weight:copy_(sm.tensor({ 1, 2, 3 }, { 3, 1 }, { device = "cuda" })) end)

local indices = tensor.indices({ 1, 2, 1, 3 }, { 2, 2 }, "cuda", 3)
local transposed = indices:transpose(1, 2)
check.tensor(count_reads(0, function() return layer(transposed) end):to("cpu"), { 2, 2, 1 }, { 1, 1, 2, 3 })
check.tensor(count_reads(1, function() return layer(transposed:to("cuda")) end):to("cpu"), { 2, 2, 1 }, { 1, 1, 2, 3 })

local logits = sm.tensor({ 0, 0, 0, 0, 0, 0 }, { 2, 3 }, { device = "cuda", requires_grad = true })
local labels = indices:select(1, 2)
local loss = count_reads(0, function() return sm.nn.cross_entropy(logits, labels) end)
assert(math.abs(loss:get() - math.log(3)) < 1e-6)
loss:backward()
check.tensor(logits.grad:to("cpu"), { 2, 3 }, { -1 / 3, 1 / 6, 1 / 6, 1 / 6, 1 / 6, -1 / 3 }, 1e-6)

local too_large = tensor.indices({ 1, 4 }, nil, "cuda", 4)
count_reads(2, function()
    check.fails("class out of range", function() layer(too_large) end)
    check.fails("class out of range", function() sm.nn.cross_entropy(logits, too_large) end)
end)
local pending = layer(indices):sum()
transposed:set_(0, 2, 2)
count_reads(2, function()
    check.fails("class out of range", function() layer(indices) end)
    check.fails("class out of range", function() sm.nn.cross_entropy(logits, labels) end)
end)
check.fails("saved input 2 was modified in place", function() pending:backward() end)

for _, invalid in ipairs({ 0, 4, 1.5, 0 / 0, math.huge }) do
    check.fails("host index class out of range", function() tensor.indices({ invalid }, nil, "cuda", 3) end)
end

local copied = tensor.indices({ 1, 2 }, nil, "cuda", 3)
copied:copy_(sm.tensor({ 1, 4 }, nil, { device = "cuda" }))
count_reads(1, function() check.fails("class out of range", function() layer(copied) end) end)

print("PASS CUDA host-checked indices, view and copy provenance, alias mutation, and device fallback")
