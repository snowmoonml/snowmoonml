-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local core_tensor = require("snowmoon.core.tensor")
local files = require("snowmoon.core.checkpoint_file")
local mapped_file = require("snowmoon.core.mapped_file")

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
assert(sm.checkpoint.with_tensors(single, function(...) return select("#", ...) end) == 3)
local sharded = directory .. "/shards.safetensors.index.json"
sm.checkpoint.write_tensors(sharded, {
    a = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }),
    b = sm.tensor({ 5, 6, 7, 8 }, { 2, 2 }),
}, { max_shard_size = 8 })
local shard_a = sm.checkpoint.read_tensor(sharded, "a")
assert(shard_a:get(1, 1) == 1 and shard_a:get(2, 2) == 4)
local owning_shard = directory .. "/shards-00001-of-00002.safetensors"
local other_shard = directory .. "/shards-00002-of-00002.safetensors"

local function opened_shards(operation)
    local original = io.open
    local count = 0
    io.open = function(path, ...)
        if path:match("%-of%-%d+%.safetensors$") then count = count + 1 end
        return original(path, ...)
    end
    local ok, result = pcall(operation)
    io.open = original
    assert(ok, result)
    return count, result
end
local count, values = opened_shards(function() return sm.checkpoint.read_tensors(sharded) end)
assert(count == 2, "full buffered read must parse each shard once")
check.tensor(values.b, { 2, 2 }, { 5, 6, 7, 8 }, 0)
local selected_count, selected = opened_shards(function()
    return sm.checkpoint.read_tensor(sharded, "a", { dtype = "float64", source_dtype = "F32" })
end)
assert(selected_count == 1 and selected:dtype() == "float64")
check.tensor(selected, { 2, 2 }, { 1, 2, 3, 4 }, 0)

assert(os.rename(other_shard, other_shard .. ".hold"))
local available, result = pcall(function()
    check.tensor(sm.checkpoint.read_tensor(sharded, "a"), { 2, 2 }, { 1, 2, 3, 4 }, 0)
    local retained = sm.checkpoint.read_tensor(sharded, "a", { mmap = true })
    assert(core_tensor.state(retained).buffer.readonly)
    assert(sm.checkpoint.tensor_shape(sharded, "a")[2] == 2)
    check.fails("missing Safetensors tensor", function()
        sm.checkpoint.read_tensor(sharded, "missing", { mmap = true })
    end)
    for _, mmap in ipairs({ false, true }) do
        check.fails("shards-00002-of-00002.safetensors", function()
            sm.checkpoint.read_tensors(sharded, { mmap = mmap })
        end)
        local entered = false
        check.fails("shards-00002-of-00002.safetensors", function()
            sm.checkpoint.with_tensors(sharded, function() entered = true end, { mmap = mmap })
        end)
        assert(not entered, "full callback must validate every shard before running")
    end
    return retained
end)
assert(os.rename(other_shard .. ".hold", other_shard))
assert(available, "reading a named tensor opened an unrelated shard: " .. tostring(result))
local retained = result

local invalid_index = directory .. "/invalid.safetensors.index.json"
local function put_index(path, entries)
    files.with_file(path, "wb", function(file)
        assert(file:write(sm.json.encode({ weight_map = entries })))
    end)
end
put_index(invalid_index, {
    a = "shards-00001-of-00002.safetensors", b = "../outside.safetensors",
})
check.fails("invalid Safetensors shard path", function()
    sm.checkpoint.read_tensor(invalid_index, "a")
end)
put_index(invalid_index, {
    a = "shards-00001-of-00002.safetensors", extra = "shards-00001-of-00002.safetensors",
})
local open_mapping = mapped_file.open
local inspected_mapping
mapped_file.open = function(path)
    inspected_mapping = open_mapping(path)
    return inspected_mapping
end
local success, problem = pcall(sm.checkpoint.read_tensor, invalid_index, "a", { mmap = true })
mapped_file.open = open_mapping
assert(not success and tostring(problem):find("Safetensors index expected tensor extra", 1, true))
check.fails("mapped file is closed", function() inspected_mapping:read_string(0, 1) end)
check.fails("Safetensors index expected tensor extra", function()
    sm.checkpoint.tensor_info(invalid_index, "a")
end)

local allocations_before = sm.memory.stats("cpu").allocations
mapped_file.open = function() error("metadata mapped a payload file") end
local inspected, inspection_error = pcall(function()
    local info = sm.checkpoint.tensor_info(sharded, "b", { mmap = true, dtype = "float64", device = "cuda" })
    assert(info.shape[1] == 2 and info.shape[2] == 2 and info.dtype == "float64" and info.device == "cuda")
    info.shape[2] = 7
    assert(sm.checkpoint.tensor_shape(sharded, "b")[2] == 2)
    local single_info = sm.checkpoint.tensor_info(single, "b", { source_dtype = "F64", dtype = "float32" })
    assert(single_info.shape[2] == 2 and single_info.dtype == "float32" and single_info.device == "cpu")
end)
mapped_file.open = open_mapping
assert(inspected, inspection_error)
assert(sm.memory.stats("cpu").allocations == allocations_before, "metadata allocated a tensor")
check.fails("source dtype mismatch", function()
    sm.checkpoint.tensor_info(sharded, "b", { source_dtype = "F64" })
end)
check.fails("dtype conversion requires floating-point tensors", function()
    sm.checkpoint.tensor_info(sharded, "b", { dtype = "int32" })
end)
check.fails("shape mismatch", function()
    sm.checkpoint.tensor_shape(sharded, "b", { shape = { 4 } })
end)

local half = directory .. "/half.safetensors"
sm.checkpoint.write_tensor(half, "half", sm.tensor({ 1.25 }, { 1 }, { dtype = "float16" }))
put_index(invalid_index, { half = "half.safetensors" })
local info = sm.checkpoint.tensor_info(invalid_index, "half", { float16 = "float32", source_dtype = "F16" })
assert(info.shape[1] == 1 and info.dtype == "float32")
check.tensor(sm.checkpoint.read_tensor(invalid_index, "half", { float16 = "float32", mmap = true }), { 1 }, { 1.25 }, 0)

assert(os.remove(owning_shard))
check.tensor(retained, { 2, 2 }, { 1, 2, 3, 4 }, 0)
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
print("PASS checkpoint selective shard reads, whole-read validation, mmap lifetime, and allocation-free tensor metadata")
