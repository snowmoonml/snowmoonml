-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local json = require("snowmoon.core.json")

local directory = os.tmpname()
os.remove(directory)
assert(os.execute("mkdir -p '" .. directory .. "'"))
local config_path = directory .. "/config.json"
local config = { model_type = "demo", size = 4, nested = setmetatable({ 1, 2 }, json.array), enabled = true }
local written = sm.checkpoint.write_config(config_path, config)
assert(type(written) == "string" and written:match("config%.json$") ~= nil)
local loaded = sm.checkpoint.read_config(config_path)
assert(loaded.model_type == "demo" and loaded.size == 4 and loaded.enabled == true
    and loaded.nested[1] == 1 and loaded.nested[2] == 2)
check.fails("already exists", function() sm.checkpoint.write_config(config_path, config) end)
sm.checkpoint.write_config(config_path, { replaced = true }, { overwrite = true })
assert(sm.checkpoint.read_config(config_path).replaced == true)
check.fails("invalid JSON config write option", function()
    sm.checkpoint.write_config(config_path, {}, { extra = 1 })
end)
check.fails("invalid JSON config read option", function()
    sm.checkpoint.read_config(config_path, { extra = 1 })
end)
local invalid_path = directory .. "/invalid.json"
local file = assert(io.open(invalid_path, "wb"))
file:write("{bad")
file:close()
check.fails("invalid JSON", function() sm.checkpoint.read_config(invalid_path) end)

local single = directory .. "/weights.safetensors"
sm.checkpoint.write_tensors(single, {
    b = sm.ones({ 2 }), a = sm.zeros({ 3 }),
})
local names = sm.checkpoint.tensor_names(single)
assert(#names == 2 and names[1] == "a" and names[2] == "b")
local sharded = directory .. "/shards.safetensors.index.json"
sm.checkpoint.write_tensors(sharded, {
    z = sm.ones({ 2 }), a = sm.zeros({ 3 }),
}, { max_shard_size = 8 })
local shard_names = sm.checkpoint.tensor_names(sharded)
assert(#shard_names == 2 and shard_names[1] == "a" and shard_names[2] == "z")
check.fails("expected a Safetensors reader callback", function()
    sm.checkpoint.with_tensors(single, nil)
end)

assert(os.execute("rm -rf '" .. directory .. "'"))
print("PASS checkpoint JSON config read/write and Safetensors tensor_names")
