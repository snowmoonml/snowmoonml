-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local directory = os.tmpname()
os.remove(directory)
assert(os.execute("mkdir -p '" .. directory .. "'"))
local single = directory .. "/weights.safetensors"
sm.checkpoint.write_tensors(single, {
    a = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }),
    b = sm.tensor({ 5, 6, 7, 8 }, { 2, 2 }):cast("float64"),
})
local a = sm.checkpoint.read_tensor(single, "a")
assert(a:dtype() == "float32" and a:get(1, 2) == 2 and a:get(2, 1) == 3)
local b = sm.checkpoint.read_tensor(single, "b", { shape = { 2, 2 }, dtype = "float32", device = "cpu" })
assert(b:dtype() == "float32" and math.abs(b:get(2, 2) - 8) < 1e-6)
local sharded = directory .. "/shards.safetensors.index.json"
sm.checkpoint.write_tensors(sharded, {
    a = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }),
    b = sm.tensor({ 5, 6, 7, 8 }, { 2, 2 }),
}, { max_shard_size = 8 })
local shard_a = sm.checkpoint.read_tensor(sharded, "a")
assert(shard_a:get(1, 1) == 1 and shard_a:get(2, 2) == 4)
check.fails("missing Safetensors tensor", function()
    sm.checkpoint.read_tensor(single, "missing")
end)
check.fails("shape mismatch", function()
    sm.checkpoint.read_tensor(single, "a", { shape = { 4 } })
end)
check.fails("nonempty string", function() sm.checkpoint.read_tensor(single, "") end)
check.fails("invalid Safetensors read_tensor option", function()
    sm.checkpoint.read_tensor(single, "a", { extra = 1 })
end)
assert(os.execute("rm -rf '" .. directory .. "'"))
print("PASS checkpoint read_tensor single/sharded with options and validation")
