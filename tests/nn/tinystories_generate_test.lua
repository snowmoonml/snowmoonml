-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local gpt_neo = require("examples.tinystories.gpt_neo")

local directory = os.tmpname()
os.remove(directory)
assert(os.execute("mkdir -p '" .. directory .. "'"))
local function write(name, content)
    local file = assert(io.open(directory .. "/" .. name, "wb"))
    assert(file:write(content))
    assert(file:close())
end
write("vocab.json", '{"<|endoftext|>":0,"a":1,"b":2}')
write("merges.txt", "#version: 0.2\n")
local config = {
    vocab_size = 3, hidden_size = 4, num_heads = 2, num_layers = 1,
    max_positions = 4, window_size = 4, context = 4, layer_norm_epsilon = 1e-5,
    seed = 31, attention_layers = { "global" }, tie_word_embeddings = false,
}
local model = gpt_neo.new(config, "cpu")
local tensors = {}
local function put(key, shape)
    local count = 1
    for _, extent in ipairs(shape) do count = count * extent end
    local values = {}
    for index = 1, count do values[index] = ((index * 11) % 13 - 6) / 20 end
    tensors[key] = sm.tensor(values, shape)
end
put("transformer.wte.weight", { 3, 4 })
put("transformer.wpe.weight", { 4, 4 })
put("transformer.h.0.ln_1.weight", { 4 })
put("transformer.h.0.ln_1.bias", { 4 })
put("transformer.h.0.ln_2.weight", { 4 })
put("transformer.h.0.ln_2.bias", { 4 })
put("transformer.h.0.attn.attention.q_proj.weight", { 4, 4 })
put("transformer.h.0.attn.attention.k_proj.weight", { 4, 4 })
put("transformer.h.0.attn.attention.v_proj.weight", { 4, 4 })
put("transformer.h.0.attn.attention.out_proj.weight", { 4, 4 })
put("transformer.h.0.attn.attention.out_proj.bias", { 4 })
put("transformer.h.0.mlp.c_fc.weight", { 16, 4 })
put("transformer.h.0.mlp.c_fc.bias", { 16 })
put("transformer.h.0.mlp.c_proj.weight", { 4, 16 })
put("transformer.h.0.mlp.c_proj.bias", { 4 })
put("transformer.ln_f.weight", { 4 })
put("transformer.ln_f.bias", { 4 })
put("lm_head.weight", { 3, 4 })
sm.checkpoint.write_tensors(directory .. "/model.safetensors", tensors)
write("config.json", [[{"model_type":"gpt_neo","vocab_size":3,"hidden_size":4,"num_heads":2,]] ..
    [["num_layers":1,"max_position_embeddings":4,"window_size":4,"context":4,]] ..
    [["activation_function":"gelu_new","attention_dropout":0,"resid_dropout":0,"embed_dropout":0,]] ..
    [["layer_norm_epsilon":0.00001,"attention_layers":["global"],"tie_word_embeddings":false}]])

local device = arg[1] or "cpu"
local runner = arg[-1] or "luajit"
local function run_generate(extra)
    local command = string.format(
        "%s examples/tinystories/generate.lua --model '%s' --prompt a --max-new-tokens 2 --temperature 0 %s 2>&1",
        runner, directory, extra)
    local handle = assert(io.popen(command, "r"))
    local result = handle:read("*a")
    assert(handle:close())
    return result
end
local output = run_generate("--device " .. device)
assert(output ~= "" and not output:find("traceback", 1, true), "TinyStories generation failed: " .. output)
assert(output:sub(1, 1) == "a", "generated text should retain the prompt")
local sample_command = string.format("%s examples/tinystories/generate.lua --model '%s' --prompt a --max-new-tokens 2 --temperature 0.8 --top-k 2 --top-p 0.9 --typical-p 0.9 --min-p 0.1 --repetition-penalty 1.1 --frequency-penalty 0.2 --presence-penalty 0.1 --eos-token-id 3 --no-repeat-ngram-size 2 --stop-token-ids 2,3 --stop-string never-matches --min-new-tokens 1 --seed 7 --device %s 2>&1",
    runner, directory, device)
local sample_handle = assert(io.popen(sample_command, "r"))
local sample_output = sample_handle:read("*a")
assert(sample_handle:close() and sample_output ~= "" and not sample_output:find("traceback", 1, true))
local invalid_command = string.format("%s examples/tinystories/generate.lua --model '%s' --prompt a --max-new-tokens 2 --temperature 0.8 --top-p 0 --device %s 2>&1",
    runner, directory, device)
local invalid_handle = assert(io.popen(invalid_command, "r"))
local invalid_output = invalid_handle:read("*a")
assert(invalid_handle:close() and invalid_output:find("--top-p must be in (0, 1]", 1, true))
local invalid_typical_command = string.format("%s examples/tinystories/generate.lua --model '%s' --prompt a --max-new-tokens 2 --temperature 0.8 --typical-p 0 --device %s 2>&1",
    runner, directory, device)
local invalid_typical_handle = assert(io.popen(invalid_typical_command, "r"))
local invalid_typical_output = invalid_typical_handle:read("*a")
assert(invalid_typical_handle:close() and invalid_typical_output:find("--typical-p must be in (0, 1]", 1, true))
local invalid_freq_command = string.format("%s examples/tinystories/generate.lua --model '%s' --prompt a --max-new-tokens 2 --frequency-penalty 3 --device %s 2>&1",
    runner, directory, device)
local invalid_freq_handle = assert(io.popen(invalid_freq_command, "r"))
local invalid_freq_output = invalid_freq_handle:read("*a")
assert(invalid_freq_handle:close()
    and invalid_freq_output:find("--frequency-penalty must be in [-2, 2]", 1, true))
local invalid_ngram_command = string.format("%s examples/tinystories/generate.lua --model '%s' --prompt a --no-repeat-ngram-size -1 --device %s 2>&1",
    runner, directory, device)
local invalid_ngram_handle = assert(io.popen(invalid_ngram_command, "r"))
local invalid_ngram_output = invalid_ngram_handle:read("*a")
assert(invalid_ngram_handle:close()
    and invalid_ngram_output:find("--no-repeat-ngram-size must be an exact integer >= 0", 1, true))
local invalid_stop_command = string.format("%s examples/tinystories/generate.lua --model '%s' --prompt a --stop-token-ids 2,bad --device %s 2>&1",
    runner, directory, device)
local invalid_stop_handle = assert(io.popen(invalid_stop_command, "r"))
local invalid_stop_output = invalid_stop_handle:read("*a")
assert(invalid_stop_handle:close()
    and invalid_stop_output:find("--stop-token-ids entries must be positive exact integers", 1, true))
local invalid_min_command = string.format("%s examples/tinystories/generate.lua --model '%s' --prompt a --max-new-tokens 1 --min-new-tokens 2 --device %s 2>&1",
    runner, directory, device)
local invalid_min_handle = assert(io.popen(invalid_min_command, "r"))
local invalid_min_output = invalid_min_handle:read("*a")
assert(invalid_min_handle:close()
    and invalid_min_output:find("--min-new-tokens cannot exceed --max-new-tokens", 1, true))
local expected = sm.no_grad(function()
    local model_instance = gpt_neo.from_pretrained(directory, { device = device })
    assert(model_instance ~= nil)
    return true
end)
assert(expected)
local precision64 = run_generate("--device " .. device .. " --precision float64")
assert(precision64 ~= "" and not precision64:find("traceback", 1, true)
    and precision64:sub(1, 1) == "a", "TinyStories float64 generation failed: " .. precision64)
if device == "cuda" then
    local supports_bf16 = require("snowmoon.backend.cuda.matmul").supports_fast_bfloat16()
    for _, precision in ipairs({ "bfloat16", "bfloat16_activations" }) do
        local result = run_generate("--device cuda --precision " .. precision)
        if supports_bf16 then
            assert(result ~= "" and not result:find("traceback", 1, true),
                "TinyStories " .. precision .. " generation failed: " .. result)
            assert(result:sub(1, 1) == "a", "generated text should retain the prompt in " .. precision)
        else
            assert(result:find("requires CUDA compute capability 8.0 or newer", 1, true),
                "TinyStories " .. precision .. " should reject unsupported CUDA hardware: " .. result)
        end
    end
else
    local rejected = run_generate("--device cpu --precision bfloat16")
    assert(rejected:find("requires --device cuda", 1, true),
        "CPU TinyStories generation should reject non-float32 precision")
end
local context_command = string.format("%s examples/tinystories/generate.lua --model '%s' --prompt a --max-new-tokens 2 --temperature 0 --context 3 --device %s 2>&1",
    runner, directory, device)
local context_handle = assert(io.popen(context_command, "r"))
local context_output = context_handle:read("*a")
assert(context_handle:close() and context_output ~= "" and not context_output:find("traceback", 1, true)
    and context_output:sub(1, 1) == "a", "TinyStories --context override failed: " .. context_output)
local invalid_context_command = string.format("%s examples/tinystories/generate.lua --model '%s' --prompt a --max-new-tokens 2 --temperature 0 --context 0 --device %s 2>&1",
    runner, directory, device)
local invalid_context_handle = assert(io.popen(invalid_context_command, "r"))
local invalid_context_output = invalid_context_handle:read("*a")
assert(invalid_context_handle:close()
    and invalid_context_output:find("--context must be an exact integer >= 1", 1, true))
local large_context_command = string.format("%s examples/tinystories/generate.lua --model '%s' --prompt a --max-new-tokens 2 --temperature 0 --context 5 --device %s 2>&1",
    runner, directory, device)
local large_context_handle = assert(io.popen(large_context_command, "r"))
local large_context_output = large_context_handle:read("*a")
assert(large_context_handle:close()
    and large_context_output:find("GPT-Neo context cannot exceed max_positions", 1, true))
local help = assert(io.popen(runner .. " examples/tinystories/generate.lua --help 2>&1", "r"))
local help_text = help:read("*a")
assert(help:close() and help_text:find("Usage:", 1, true))
assert(os.execute("rm -rf '" .. directory .. "'"))
print("PASS TinyStories cached generation CLI and tokenizer/model loading")
