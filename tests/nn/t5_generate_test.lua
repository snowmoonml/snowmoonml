-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local t5 = require("examples.t5.t5_model")

local directory, tokenizer_dir = os.tmpname(), os.tmpname()
os.remove(directory); os.remove(tokenizer_dir)
assert(os.execute("mkdir -p '" .. directory .. "'"))
assert(os.execute("mkdir -p '" .. tokenizer_dir .. "'"))
local function write(path, content)
    local file = assert(io.open(path, "wb"))
    assert(file:write(content))
    assert(file:close())
end
write(tokenizer_dir .. "/vocab.json",
    '{"<|endoftext|>":0,"a":1,"b":2,"c":3,"d":4,"e":5,"f":6}')
write(tokenizer_dir .. "/merges.txt", "#version: 0.2\n")
local config = t5.config_from_hf({
    model_type = "t5", vocab_size = 7, d_model = 8, d_kv = 4, d_ff = 8, num_layers = 1,
    num_decoder_layers = 1, num_heads = 2, relative_attention_num_buckets = 6,
    relative_attention_max_distance = 8, dropout_rate = 0, layer_norm_epsilon = 1e-6,
    feed_forward_proj = "relu", dtype = "float32", seed = 31, context = 4,
    pad_token_id = 1, decoder_start_token_id = 1, tie_word_embeddings = false,
})
local model = t5.new(config, "cpu")
t5.save_pretrained(model, directory, { overwrite = true })
local device = arg[1] or "cpu"
local runner = arg[-1] or "luajit"
local function run_generate(extra)
    local command = string.format(
        "%s examples/t5/generate.lua --model '%s' --tokenizer-dir '%s' --prompt a --max-new-tokens 2 --temperature 0 --device %s %s 2>&1",
        runner, directory, tokenizer_dir, device, extra or "")
    local handle = assert(io.popen(command, "r"))
    local output = handle:read("*a")
    assert(handle:close())
    return output
end
local output = run_generate()
assert(output ~= "" and not output:find("traceback", 1, true), "T5 generation failed: " .. output)
local sampled = run_generate("--temperature 0.8 --top-k 3 --top-p 0.9 --typical-p 0.9 --min-p 0.1 --repetition-penalty 1.1 --frequency-penalty 0.2 --presence-penalty 0.1 --eos-token-id 7 --no-repeat-ngram-size 2 --stop-token-ids 3,5 --min-new-tokens 1 --seed 7")
assert(sampled ~= "" and not sampled:find("traceback", 1, true))
local context_output = run_generate("--context 3")
assert(context_output ~= "" and not context_output:find("traceback", 1, true))
local large_context = run_generate("--context 5")
assert(large_context:find("T5 context override cannot exceed the saved model context", 1, true))
local precision64 = run_generate("--precision float64")
assert(precision64 ~= "" and not precision64:find("traceback", 1, true))
local invalid = run_generate("--temperature 0.8 --top-p 0")
assert(invalid:find("--top-p must be in (0, 1]", 1, true))
local invalid_min = run_generate("--min-new-tokens 3")
assert(invalid_min:find("cannot exceed --max-new-tokens", 1, true))
local invalid_precision = run_generate("--precision bfloat16")
assert(invalid_precision:find("--precision must be float32 or float64", 1, true))
assert(os.execute("rm -rf '" .. directory .. "' '" .. tokenizer_dir .. "'"))
print("PASS " .. device .. " T5 cached generation CLI and tokenizer/model loading")
