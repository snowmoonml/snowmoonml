-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local directory = os.tmpname()
os.remove(directory)
assert(os.execute("mkdir -p '" .. directory .. "'"))
local single = directory .. "/weights.safetensors"
sm.checkpoint.write_tensors(single, {
    weight = sm.ones({ 2, 2 }), bias = sm.zeros({ 2 }),
}, { metadata = { framework = "snowmoon", note = "line\nok" } })
local metadata = sm.checkpoint.metadata(single)
assert(metadata.framework == "snowmoon" and metadata.note == "line\nok" and metadata.total_size == nil)
assert(sm.checkpoint.has_tensor(single, "weight") == true)
assert(sm.checkpoint.has_tensor(single, "bias") == true)
assert(sm.checkpoint.has_tensor(single, "missing") == false)
assert(sm.checkpoint.tensor_count(single) == 2)
local extra = directory .. "/extra.safetensors"
sm.checkpoint.write_tensor(extra, "value", sm.tensor({ 9, 10 }, { 2 }))
assert(sm.checkpoint.read_tensor(extra, "value"):get(2) == 10)
local info = sm.checkpoint.tensor_info(extra, "value")
assert(info.shape[1] == 2 and info.dtype == "float32" and info.device == "cpu")
local shape_only = sm.checkpoint.tensor_shape(extra, "value")
assert(shape_only[1] == 2)
local config_alias = directory .. "/alias-config.json"
sm.checkpoint.save_config(config_alias, { ok = true })
assert(sm.checkpoint.load_config(config_alias).ok == true)
check.fails("already exists", function()
    sm.checkpoint.write_tensor(extra, "value", sm.tensor({ 1 }, { 1 }))
end)
sm.checkpoint.write_tensor(extra, "value", sm.tensor({ 1 }, { 1 }), { overwrite = true })
assert(sm.checkpoint.read_tensor(extra, "value"):get(1) == 1)
check.fails("nonempty non-reserved", function()
    sm.checkpoint.write_tensor(extra, "", sm.ones({ 1 }), { overwrite = true })
end)
check.fails("must be a tensor", function()
    sm.checkpoint.write_tensor(extra, "bad", 1, { overwrite = true })
end)
local sharded = directory .. "/shards.safetensors.index.json"
sm.checkpoint.write_tensors(sharded, {
    weight = sm.ones({ 2, 2 }), bias = sm.zeros({ 2 }),
}, { max_shard_size = 12, metadata = { framework = "snowmoon" } })
local sharded_metadata = sm.checkpoint.metadata(sharded)
assert(sharded_metadata.framework == "snowmoon" and sharded_metadata.total_size == 24)
assert(sm.checkpoint.has_tensor(sharded, "weight") == true)
assert(sm.checkpoint.has_tensor(sharded, "missing") == false)
assert(sm.checkpoint.tensor_count(sharded) == 2)
check.fails("nonempty string", function() sm.checkpoint.has_tensor(single, "") end)
check.fails("invalid Safetensors read option", function()
    sm.checkpoint.metadata(single, { extra = true })
end)
assert(os.execute("rm -rf '" .. directory .. "'"))
print("PASS checkpoint metadata and has_tensor for single/sharded files")
