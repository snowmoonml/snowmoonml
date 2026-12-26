-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local t5 = require("examples.t5.t5_model")
local train_module = require("examples.t5.train")

local device = arg[1] or "cpu"
local directory, tokenizer_dir, corpus, checkpoint, output = os.tmpname(), os.tmpname(),
    os.tmpname(), os.tmpname() .. ".chk", os.tmpname()
local checkpoint64, output64 = os.tmpname() .. ".chk64", os.tmpname()
local corpus2, relocated, bad_model, bad_tokenizer = os.tmpname(), os.tmpname(), os.tmpname(), os.tmpname()
for _, path in ipairs({ directory, tokenizer_dir, corpus, output, output64, corpus2, relocated,
    bad_model, bad_tokenizer }) do os.remove(path) end
os.remove(checkpoint); os.remove(checkpoint64)
assert(os.execute("mkdir -p '" .. directory .. "' '" .. tokenizer_dir .. "' '" .. output .. "' '"
    .. output64 .. "'"))
local function write(path, content)
    local file = assert(io.open(path, "wb"))
    assert(file:write(content))
    assert(file:close())
end
local vocab = '{"<|endoftext|>":0,"a":1,"b":2,"c":3,"d":4,"e":5,"f":6}'
write(tokenizer_dir .. "/vocab.json", vocab)
write(tokenizer_dir .. "/merges.txt", "#version: 0.2\n")
write(corpus, "ab\tcd\nde\tabc\nca\tbe\n")
write(corpus2, "cd\tab\nfe\tca\nba\tce\n")
local config = t5.config_from_hf({
    model_type = "t5", vocab_size = 7, d_model = 4, d_kv = 2, d_ff = 4, num_layers = 1,
    num_decoder_layers = 1, num_heads = 2, relative_attention_num_buckets = 4,
    relative_attention_max_distance = 4, dropout_rate = 0, layer_norm_epsilon = 1e-6,
    feed_forward_proj = "relu", dtype = "float32", seed = 41, context = 4,
    pad_token_id = 0, eos_token_id = 1, decoder_start_token_id = 0, tie_word_embeddings = false,
})
local model = t5.new(config, device)
t5.save_pretrained(model, directory, { overwrite = true })
assert(train_module._next_random(123456789) == 231794730)
local runner = arg[-1] or "luajit"
local function run_cli(extra, data, model_dir, tokenizer_override)
    local command = string.format(
        "%s examples/t5/train.lua --model '%s' --tokenizer-dir '%s' --data '%s' --device %s --batch-size 2 --context 4 --lr 0.01 --seed 7 %s 2>&1",
        runner, model_dir or directory, tokenizer_override or tokenizer_dir, data or corpus, device, extra or "")
    local handle = assert(io.popen(command, "r"))
    local result = handle:read("*a")
    handle:close()
    return result:find("step=", 1, true) ~= nil, result
end
local function train(extra, data, model_dir, tokenizer_override)
    local success, result = run_cli(extra, data, model_dir, tokenizer_override)
    assert(success, "T5 training failed: " .. result)
    assert(result ~= "" and not result:find("traceback", 1, true), "T5 training failed: " .. result)
    return result
end
local function train_fails(expected, extra, data, model_dir, tokenizer_override)
    local success, result = run_cli(extra, data, model_dir, tokenizer_override)
    assert(not success, "T5 training unexpectedly succeeded: " .. result)
    assert(result:find(expected, 1, true), "expected '" .. expected .. "' in: " .. result)
end
local uninterrupted_path, resumed_path = checkpoint .. ".uninterrupted", checkpoint .. ".resumed"
local uninterrupted = train("--steps 4 --checkpoint '" .. uninterrupted_path .. "'")
local first = train("--steps 2 --checkpoint '" .. checkpoint .. "'")
local resumed = train("--steps 4 --resume '" .. checkpoint .. "' --checkpoint '" .. resumed_path .. "'")
assert(resumed == uninterrupted)
local function contents(path)
    return require("snowmoon.core.checkpoint_file").with_file(path, "rb",
        function(file) return assert(file:read("*a")) end)
end
assert(contents(resumed_path) == contents(uninterrupted_path))
os.remove(uninterrupted_path); os.remove(resumed_path)
assert(os.execute("cp -R '" .. directory .. "' '" .. relocated .. "'"))
assert(train("--steps 4 --resume '" .. checkpoint .. "'", corpus, relocated) == uninterrupted)
train_fails("checkpoint training data identity mismatch", "--steps 4 --resume '" .. checkpoint .. "'", corpus2)
assert(os.execute("cp -R '" .. directory .. "' '" .. bad_model .. "'"))
local bad_config = assert(io.open(bad_model .. "/config.json", "rb"))
local bad_content = bad_config:read("*a")
bad_config:close()
write(bad_model .. "/config.json", (bad_content:gsub('"feed_forward_proj":"relu"', '"feed_forward_proj":"gelu"')))
train_fails("checkpoint model identity mismatch", "--steps 4 --resume '" .. checkpoint .. "'", corpus, bad_model)
assert(os.execute("cp -R '" .. tokenizer_dir .. "' '" .. bad_tokenizer .. "'"))
write(bad_tokenizer .. "/vocab.json",
    '{"<|endoftext|>":0,"a":1,"b":2,"c":3,"d":4,"e":5,"f":6,"g":7}')
train_fails("checkpoint tokenizer identity mismatch", "--steps 4 --resume '" .. checkpoint .. "'",
    corpus, nil, bad_tokenizer)
local saved_output = train("--steps 4 --batch-size 2 --output '" .. output .. "' --overwrite")
assert(train("--steps 4 --batch-size 2 --output '" .. output .. "' --overwrite") == saved_output)
local restored = t5.from_pretrained(output, { device = device })
assert(restored.config.context == 4 and restored.config.model_type == "t5")
local initial = t5.from_pretrained(directory, { device = device, context = 4 })
local source_probe = sm.indices({ 2, 3 }, { 1, 2 }, { device = device, dtype = "int64" })
local decoder_probe = sm.indices({ 0, 4 }, { 1, 2 }, { device = device, dtype = "int64" })
assert(restored(source_probe, { decoder_input_ids = decoder_probe }):isfinite():all():get())
assert((restored(source_probe, { decoder_input_ids = decoder_probe })
    - initial(source_probe, { decoder_input_ids = decoder_probe })):abs():max():get() > 1e-3)
local float64_uninterrupted = train("--precision float64 --steps 4 --batch-size 2")
local float64_first = train("--precision float64 --steps 2 --checkpoint '" .. checkpoint64 .. "'")
local float64_resumed = train("--precision float64 --steps 4 --resume '" .. checkpoint64 .. "'")
assert(float64_resumed == float64_uninterrupted)
train_fails("checkpoint model identity mismatch", "--precision float32 --steps 4 --resume '" .. checkpoint64 .. "'")
train_fails("--precision must be float32 or float64", "--precision bfloat16 --steps 1")
local float64_saved = train("--precision float64 --steps 4 --batch-size 2 --output '" .. output64 .. "' --overwrite")
assert(float64_saved == float64_uninterrupted)
local restored64 = t5.from_pretrained(output64, { device = device })
assert(restored64.config.dtype == "float64" and restored64.config.context == 4)
assert(restored64(source_probe, { decoder_input_ids = decoder_probe }):dtype() == "float64")
assert(os.execute("rm -rf '" .. directory .. "' '" .. tokenizer_dir .. "' '" .. output .. "' '" .. output64
    .. "' '" .. corpus .. "' '" .. corpus2 .. "' '" .. checkpoint .. "' '" .. checkpoint64 .. "' '"
    .. relocated .. "' '" .. bad_model .. "' '" .. bad_tokenizer .. "'"))
print("PASS " .. device .. " T5 training CLI, exact sampler/identity, bounds, precision resume parity, and model export")
