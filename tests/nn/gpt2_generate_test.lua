-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local gpt2 = require("examples.gpt2.gpt2_model")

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
write(tokenizer_dir .. "/vocab.json", '{"<|endoftext|>":0,"a":1,"b":2}')
write(tokenizer_dir .. "/merges.txt", "#version: 0.2\n")
local config = gpt2.config_from_hf({
    model_type = "gpt2", vocab_size = 3, n_positions = 6, n_ctx = 6,
    n_embd = 4, n_head = 2, n_layer = 1, n_inner = 8,
    activation_function = "gelu_new", layer_norm_epsilon = 1e-5,
    tie_word_embeddings = false, context = 6,
})
local model = gpt2.new(config, "cpu")
gpt2.save_pretrained(model, directory)

local device = arg[1] or "cpu"
local runner = arg[-1] or "luajit"
local function run_generate(extra)
    local command = string.format(
        "%s examples/gpt2/generate.lua --model '%s' --tokenizer-dir '%s' --prompt a --max-new-tokens 2 --temperature 0 --device %s %s 2>&1",
        runner, directory, tokenizer_dir, device, extra or "")
    local handle = assert(io.popen(command, "r"))
    local output = handle:read("*a")
    assert(handle:close())
    return output
end
local output = run_generate()
assert(output ~= "" and not output:find("traceback", 1, true), "GPT-2 generation failed: " .. output)
assert(output:sub(1, 1) == "a", "generated text should retain the prompt")
local context_output = run_generate("--context 4")
assert(context_output ~= "" and not context_output:find("traceback", 1, true),
    "GPT-2 explicit context generation failed: " .. context_output)
local sampled = run_generate("--temperature 0.8 --top-k 3 --top-p 0.9 --typical-p 0.9 --min-p 0.1 --repetition-penalty 1.1 --frequency-penalty 0.2 --presence-penalty 0.1 --eos-token-id 3 --no-repeat-ngram-size 2 --stop-token-ids 2,3 --stop-string never-matches --min-new-tokens 1 --seed 7")
assert(sampled ~= "" and not sampled:find("traceback", 1, true), "GPT-2 sampled generation failed: " .. sampled)
assert(sampled:sub(1, 1) == "a")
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
local invalid_top = run_generate("--temperature 0.8 --top-p 0")
assert(invalid_top:find("--top-p must be in (0, 1]", 1, true))
local invalid_typical = run_generate("--temperature 0.8 --typical-p 0")
assert(invalid_typical:find("--typical-p must be in (0, 1]", 1, true))
local invalid_context = run_generate("--context 0")
assert(invalid_context:find("--context must be an exact integer >= 1", 1, true))
local precision64 = run_generate("--precision float64")
assert(precision64 ~= "" and not precision64:find("traceback", 1, true)
    and precision64:sub(1, 1) == "a", "GPT-2 float64 generation failed: " .. precision64)
if device == "cuda" then
    for _, precision in ipairs({ "bfloat16", "bfloat16_activations" }) do
        local result = run_generate("--precision " .. precision)
        assert(result ~= "" and not result:find("traceback", 1, true),
            "GPT-2 " .. precision .. " generation failed: " .. result)
        assert(result:sub(1, 1) == "a", "generated text should retain the prompt in " .. precision)
    end
else
    local rejected = run_generate("--precision bfloat16")
    assert(rejected:find("requires --device cuda", 1, true),
        "CPU GPT-2 generation should reject non-float32 precision")
end
assert(os.execute("rm -rf '" .. directory .. "' '" .. tokenizer_dir .. "'"))
print("PASS " .. device .. " GPT-2 cached generation CLI and tokenizer/model loading")
