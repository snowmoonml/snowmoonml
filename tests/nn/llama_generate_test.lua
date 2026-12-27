-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local llama_model = require("examples.llama.llama_model")

local directory, tokenizer_dir = os.tmpname(), os.tmpname()
os.remove(directory)
os.remove(tokenizer_dir)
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
local config = {
    model_type = "llama", vocab_size = 7, hidden_size = 4, num_attention_heads = 2,
    num_key_value_heads = 1, intermediate_size = 8, num_hidden_layers = 1,
    max_position_embeddings = 6, rms_norm_eps = 1e-5, rope_theta = 10000,
    tie_word_embeddings = true,
}
local model = llama_model.new(llama_model.config_from_hf(config), "cpu")
-- Use a tiny deterministic state dict before saving the synthetic directory.
local tensors = {
    ["model.embed_tokens.weight"] = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
        17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28 }, { 7, 4 }),
}
local prefix = "model.layers.0"
tensors[prefix .. ".input_layernorm.weight"] = sm.ones({ 4 })
tensors[prefix .. ".self_attn.q_proj.weight"] = sm.ones({ 4, 4 })
tensors[prefix .. ".self_attn.k_proj.weight"] = sm.ones({ 2, 4 })
tensors[prefix .. ".self_attn.v_proj.weight"] = sm.ones({ 2, 4 })
tensors[prefix .. ".self_attn.o_proj.weight"] = sm.ones({ 4, 4 })
tensors[prefix .. ".post_attention_layernorm.weight"] = sm.ones({ 4 })
tensors[prefix .. ".mlp.gate_proj.weight"] = sm.ones({ 8, 4 })
tensors[prefix .. ".mlp.up_proj.weight"] = sm.ones({ 8, 4 })
tensors[prefix .. ".mlp.down_proj.weight"] = sm.ones({ 4, 8 })
tensors["model.norm.weight"] = sm.ones({ 4 })
llama_model.load_hf_weights(model, tensors)
llama_model.save_pretrained(model, directory)
local device = arg[1] or "cpu"
local runner = arg[-1] or "luajit"
local function run_generate(extra)
    local command = string.format(
        "%s examples/llama/generate.lua --model '%s' --tokenizer-dir '%s' --prompt a --max-new-tokens 2 --temperature 0 --device %s %s 2>&1",
        runner, directory, tokenizer_dir, device, extra or "")
    local handle = assert(io.popen(command, "r"))
    local output = handle:read("*a")
    assert(handle:close())
    return output
end
local output = run_generate()
assert(output ~= "" and not output:find("traceback", 1, true), "Llama generation failed: " .. output)
assert(output:sub(1, 1) == "a", "generated text should retain the prompt")
local sampled = run_generate("--temperature 0.8 --top-k 3 --top-p 0.9 --typical-p 0.9 --min-p 0.1 --repetition-penalty 1.1 --frequency-penalty 0.2 --presence-penalty 0.1 --eos-token-id 7 --no-repeat-ngram-size 2 --stop-token-ids 3,5 --min-new-tokens 1 --seed 7")
assert(sampled ~= "" and not sampled:find("traceback", 1, true),
    "Llama sampled generation failed: " .. sampled)
assert(sampled:sub(1, 1) == "a", "sampled generation should retain the prompt")
local stopped_string = run_generate("--temperature 0.8 --stop-string never-matches --min-new-tokens 1 --seed 7")
assert(stopped_string ~= "" and not stopped_string:find("traceback", 1, true))
local minimum = run_generate("--temperature 0.8 --top-p 0.9 --min-new-tokens 1 --seed 7")
assert(minimum ~= "" and not minimum:find("traceback", 1, true))
local invalid_min = run_generate("--max-new-tokens 1 --min-new-tokens 2")
assert(invalid_min:find("--min-new-tokens cannot exceed --max-new-tokens", 1, true))
local invalid_freq = run_generate("--temperature 0.8 --frequency-penalty 3")
assert(invalid_freq:find("--frequency-penalty must be in [-2, 2]", 1, true))
local invalid_eos = run_generate("--eos-token-id 0")
assert(invalid_eos:find("--eos-token-id must be an exact integer >= 1", 1, true))
local invalid_ngram = run_generate("--no-repeat-ngram-size -1")
assert(invalid_ngram:find("--no-repeat-ngram-size must be an exact integer >= 0", 1, true))
local invalid_stop = run_generate("--stop-token-ids 3,bad")
assert(invalid_stop:find("--stop-token-ids entries must be positive exact integers", 1, true))
local invalid = run_generate("--temperature 0.8 --top-p 0")
assert(invalid:find("--top-p must be in (0, 1]", 1, true),
    "Llama generation should reject invalid top-p")
local invalid_typical = run_generate("--temperature 0.8 --typical-p 0")
assert(invalid_typical:find("--typical-p must be in (0, 1]", 1, true),
    "Llama generation should reject invalid typical-p")
local context_output = run_generate("--context 4")
assert(context_output ~= "" and not context_output:find("traceback", 1, true)
    and context_output:sub(1, 1) == "a", "Llama --context override failed: " .. context_output)
local invalid_context = run_generate("--context 0")
assert(invalid_context:find("--context must be an exact integer >= 1", 1, true))
local large_context = run_generate("--context 7")
assert(large_context:find("Llama context cannot exceed max_position_embeddings", 1, true))
local precision64 = run_generate("--precision float64")
assert(precision64 ~= "" and not precision64:find("traceback", 1, true)
    and precision64:sub(1, 1) == "a", "Llama float64 generation failed: " .. precision64)
if device == "cuda" then
    local supports_bf16 = require("snowmoon.backend.cuda.matmul").supports_fast_bfloat16()
    for _, precision in ipairs({ "bfloat16", "bfloat16_activations" }) do
        local result = run_generate("--precision " .. precision)
        if supports_bf16 then
            assert(result ~= "" and not result:find("traceback", 1, true),
                "Llama " .. precision .. " generation failed: " .. result)
            assert(result:sub(1, 1) == "a", "generated text should retain the prompt in " .. precision)
        else
            assert(result:find("requires CUDA compute capability 8.0 or newer", 1, true),
                "Llama " .. precision .. " should reject unsupported CUDA hardware: " .. result)
        end
    end
else
    local rejected = run_generate("--precision bfloat16")
    assert(rejected:find("requires --device cuda", 1, true),
        "CPU generation should reject non-float32 precision")
end
assert(os.execute("rm -rf '" .. directory .. "' '" .. tokenizer_dir .. "'"))
print("PASS " .. device .. " Llama cached generation CLI and tokenizer/model loading")
