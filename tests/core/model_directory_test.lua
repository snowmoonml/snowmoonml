-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local model_directory = require("snowmoon.core.model_directory")
local publish = model_directory.publish
local files = require("snowmoon.core.checkpoint_file")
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

local created = root .. "/created"
publish(created, true, function(staging) write(staging .. "/config.json", "created") end)
assert(read(created .. "/config.json") == "created")
local blocker = root .. "/blocker"
write(blocker, "file")
check.fails("is not a directory", function()
    publish(blocker, true, function() end)
end)
check.fails("expected a model directory path", function() publish("", true, function() end) end)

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
assert(sm and #read(directory_model .. "/model.safetensors") > 0)

assert(os.execute("rm -rf '" .. root .. "'"))
print("PASS atomic model directory staging, directory swap, nested outputs, failure preservation, and adapter integration")
