-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local model_directory = require("snowmoon.core.model_directory")
local publish = model_directory.publish
local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.checkpoint.header_json")
local check = require("tests.check")

local root = os.tmpname()
os.remove(root)
assert(os.execute("mkdir -p '" .. root .. "'"))
local directory = root .. "/model"
assert(os.execute("mkdir -p '" .. directory .. "'"))
local function write(path, content)
    local file = assert(io.open(path, "wb"))
    assert(file:write(content))
    assert(file:close())
end
local function read(path)
    return files.with_file(path, "rb", function(file) return assert(file:read("*a")) end)
end
local function temp_entries()
    local handle = assert(io.popen("find '" .. root .. "' -maxdepth 1 -name '.snowmoon-*' -print"))
    local result = handle:read("*a")
    handle:close()
    return result
end

write(directory .. "/config.json", "old-config")
write(directory .. "/keep.txt", "keep")
publish(directory, true, function(staging)
    write(staging .. "/config.json", "new-config")
    write(staging .. "/weights.bin", "weights")
end)
assert(read(directory .. "/config.json") == "new-config")
assert(read(directory .. "/weights.bin") == "weights")
assert(read(directory .. "/keep.txt") == "keep")
assert(os.execute("mkdir '" .. directory .. "/nested'"))
assert(os.execute("ln -s '" .. root .. "' '" .. directory .. "/redirect'"))
publish(directory, true, function(staging)
    check.fails("inside the staged directory", function()
        model_directory.output(staging, "../outside.safetensors")
    end)
    check.fails("inside the staged directory", function()
        model_directory.output(staging, "redirect/outside.safetensors")
    end)
    write(model_directory.output(staging, "nested/local.safetensors"), "nested")
end)
assert(read(directory .. "/nested/local.safetensors") == "nested")
assert(not files.exists(root .. "/outside.safetensors"))

local alias = root .. "/alias"
assert(os.execute("ln -s '" .. directory .. "' '" .. alias .. "'"))
check.fails("requires a real directory", function() publish(alias, true, function() end) end)
assert(model_directory.read(alias, function(path) return read(path .. "/config.json") end) == "new-config")

local ok, problem = pcall(publish, directory, true, function(staging)
    write(staging .. "/config.json", "partial")
    error("interrupted publication")
end)
assert(not ok and tostring(problem):find("interrupted publication", 1, true))
assert(read(directory .. "/config.json") == "new-config")
assert(read(directory .. "/weights.bin") == "weights")
assert(read(directory .. "/keep.txt") == "keep")
assert(temp_entries() == "")

local layout = root .. "/layout"
assert(os.execute("mkdir '" .. layout .. "' '" .. layout .. "/nested'"))
local mono_name, index_name = "model.safetensors", "model.safetensors.index.json"
local mono_path, index_path = layout .. "/" .. mono_name, layout .. "/" .. index_name
write(mono_path, "old-weights")
write(layout .. "/engine.safetensors", "fallback")
write(layout .. "/nested/" .. index_name, "custom-index")
write(layout .. "/.settings", "hidden settings")
check.fails("already exists", function()
    publish(layout, false, function(staging)
        model_directory.weight_output(staging, index_name, false)
    end)
end)
assert(read(mono_path) == "old-weights" and not files.exists(index_path))

local external = root .. "/external"
write(external, "outside model")
assert(os.remove(mono_path))
assert(os.execute("ln -s '" .. external .. "' '" .. mono_path .. "'"))
publish(layout, true, function(staging)
    write(model_directory.weight_output(staging, "nested/" .. mono_name, true), "custom-weights")
    assert(files.exists(staging .. "/" .. mono_name))
    write(model_directory.weight_output(staging, "./" .. index_name, true), "new-index")
end)
assert(not files.exists(mono_path) and read(index_path) == "new-index")
assert(read(external) == "outside model")
assert(read(layout .. "/engine.safetensors") == "fallback")
assert(read(layout .. "/nested/" .. mono_name) == "custom-weights")
assert(read(layout .. "/nested/" .. index_name) == "custom-index")
assert(read(layout .. "/.settings") == "hidden settings")
check.fails("already exists", function()
    publish(layout, false, function(staging)
        model_directory.weight_output(staging, mono_name, false)
    end)
end)
assert(read(index_path) == "new-index" and not files.exists(mono_path))

assert(os.remove(index_path))
assert(os.execute("mkdir '" .. index_path .. "'"))
write(index_path .. "/keep.txt", "directory contents")
check.fails("cannot retire previous model weights", function()
    publish(layout, true, function(staging)
        model_directory.weight_output(staging, mono_name, true)
    end)
end)
assert(read(index_path .. "/keep.txt") == "directory contents")
assert(not files.exists(mono_path) and temp_entries() == "")

local created = root .. "/created"
publish(created, true, function(staging) write(staging .. "/config.json", "created") end)
assert(read(created .. "/config.json") == "created")
local blocker = root .. "/blocker"
write(blocker, "file")
check.fails("is not a directory", function()
    publish(blocker, true, function() end)
end)
check.fails("expected a model directory path", function() publish("", true, function() end) end)

local replaced, held = root .. "/replaced", root .. "/held"
publish(replaced, false, function(stage) write(stage .. "/data", "before") end)
check.fails("model directory changed during publication", function()
    publish(replaced, true, function(stage)
        write(stage .. "/data", "staged")
        assert(os.rename(replaced, held))
        assert(os.execute("mkdir '" .. replaced .. "'"))
        write(replaced .. "/data", "external")
    end)
end)
assert(read(held .. "/data") == "before" and read(replaced .. "/data") == "external")
assert(temp_entries() == "")

local directory_model = root .. "/t5"
assert(os.execute("mkdir -p '" .. directory_model .. "'"))
local t5 = require("examples.t5.t5_model")
local config = t5.config_from_hf({
    model_type = "t5", vocab_size = 7, d_model = 4, d_kv = 2, d_ff = 4, num_layers = 1,
    num_decoder_layers = 1, num_heads = 2, relative_attention_num_buckets = 4,
    relative_attention_max_distance = 4, dropout_rate = 0, layer_norm_epsilon = 1e-6,
    feed_forward_proj = "relu", dtype = "float32", seed = 7, context = 4,
    pad_token_id = 0, eos_token_id = 1, decoder_start_token_id = 0, tie_word_embeddings = false,
})
local model = t5.new(config, "cpu")
t5.save_pretrained(model, directory_model)
write(directory_model .. "/extra.txt", "extra")
local before_config, before_weights = read(directory_model .. "/config.json"),
    read(directory_model .. "/model.safetensors")
local atomic_write = files.atomic_write
files.atomic_write = function(path, ...)
    if path:sub(-12) == "/config.json" then error("injected adapter publish failure") end
    return atomic_write(path, ...)
end
local saved, failure = pcall(t5.save_pretrained, model, directory_model, { overwrite = true })
files.atomic_write = atomic_write
assert(not saved and tostring(failure):find("injected adapter publish failure", 1, true))
assert(read(directory_model .. "/config.json") == before_config)
assert(read(directory_model .. "/model.safetensors") == before_weights)
assert(read(directory_model .. "/extra.txt") == "extra")
assert(temp_entries() == "")
t5.save_pretrained(model, directory_model, { overwrite = true })
assert(read(directory_model .. "/extra.txt") == "extra")
local t5_mono, t5_index = directory_model .. "/" .. mono_name, directory_model .. "/" .. index_name
local write_tensors = sm.checkpoint.write_tensors
local function failed_transition(options)
    sm.checkpoint.write_tensors = function(path, ...)
        write_tensors(path, ...)
        error("injected failure after writing replacement weights")
    end
    local success, message = pcall(t5.save_pretrained, model, directory_model, options)
    sm.checkpoint.write_tensors = write_tensors
    assert(not success and tostring(message):find("injected failure after writing replacement weights", 1, true))
    assert(read(directory_model .. "/config.json") == before_config)
    assert(read(directory_model .. "/extra.txt") == "extra")
    assert(temp_entries() == "")
end
local sharded = { overwrite = true, max_shard_size = 64 }
failed_transition(sharded)
assert(read(t5_mono) == before_weights and not files.exists(t5_index))
t5.save_pretrained(model, directory_model, sharded)
assert(not files.exists(t5_mono))
local index_contents = read(t5_index)
local shard_bytes = {}
for _, name in pairs(json.decode(index_contents, true).weight_map) do
    if shard_bytes[name] == nil then shard_bytes[name] = read(directory_model .. "/" .. name) end
end
assert(next(shard_bytes))
failed_transition({ overwrite = true })
assert(read(t5_index) == index_contents and not files.exists(t5_mono))
for name, bytes in pairs(shard_bytes) do assert(read(directory_model .. "/" .. name) == bytes) end
t5.save_pretrained(model, directory_model, { overwrite = true })
assert(read(t5_mono) == before_weights and not files.exists(t5_index))
t5.from_pretrained(directory_model, { device = "cpu" })
for name, bytes in pairs(shard_bytes) do assert(read(directory_model .. "/" .. name) == bytes) end

assert(os.execute("rm -rf '" .. root .. "'"))
print("PASS atomic model directory staging, directory swap, nested outputs, failure preservation, and adapter integration")
