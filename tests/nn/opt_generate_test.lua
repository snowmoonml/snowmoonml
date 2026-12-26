-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local opt = require("examples.opt.opt_model")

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
local config = opt.config_from_hf({
    model_type = "opt", vocab_size = 7, hidden_size = 4, ffn_dim = 6, num_attention_heads = 2,
    num_hidden_layers = 1, max_position_embeddings = 6, word_embed_proj_dim = 4,
    do_layer_norm_before = true, activation_function = "relu", enable_bias = true,
    dtype = "float32", seed = 31,
})
local model = opt.new(config, "cpu")
opt.save_pretrained(model, directory)
local device = arg[1] or "cpu"
local runner = arg[-1] or "luajit"
local function run_generate(extra)
    local command = string.format(
        "%s examples/opt/generate.lua --model '%s' --tokenizer-dir '%s' --prompt a --max-new-tokens 2 --temperature 0 --device %s %s 2>&1",
        runner, directory, tokenizer_dir, device, extra or "")
    local handle = assert(io.popen(command, "r"))
    local output = handle:read("*a")
    assert(handle:close())
    return output
end
local output = run_generate()
assert(output ~= "" and not output:find("traceback", 1, true), "OPT generation failed: " .. output)
assert(output:sub(1, 1) == "a")
local sampled = run_generate("--temperature 0.8 --top-k 3 --top-p 0.9 --typical-p 0.9 --min-p 0.1 --repetition-penalty 1.1 --frequency-penalty 0.2 --presence-penalty 0.1 --eos-token-id 7 --no-repeat-ngram-size 2 --stop-token-ids 3,5 --min-new-tokens 1 --seed 7")
assert(sampled ~= "" and not sampled:find("traceback", 1, true))
local context_output = run_generate("--context 4")
assert(context_output ~= "" and not context_output:find("traceback", 1, true)
    and context_output:sub(1, 1) == "a")
local large_context = run_generate("--context 7")
assert(large_context:find("OPT context cannot exceed max_position_embeddings", 1, true))
local precision64 = run_generate("--precision float64")
assert(precision64 ~= "" and not precision64:find("traceback", 1, true)
    and precision64:sub(1, 1) == "a")
local invalid = run_generate("--temperature 0.8 --top-p 0")
assert(invalid:find("--top-p must be in (0, 1]", 1, true))
if device == "cuda" then
    local supports_bf16 = require("snowmoon.backend.cuda.matmul").supports_fast_bfloat16()
    for _, precision in ipairs({ "bfloat16", "bfloat16_activations" }) do
        local result = run_generate("--precision " .. precision)
        if supports_bf16 then
            assert(result ~= "" and not result:find("traceback", 1, true),
                "OPT " .. precision .. " generation failed: " .. result)
        else
            assert(result:find("requires CUDA compute capability 8.0 or newer", 1, true),
                "OPT should reject " .. precision .. " on this GPU")
        end
    end
else
    local rejected = run_generate("--precision bfloat16")
    assert(rejected:find("requires --device cuda", 1, true))
end
assert(os.execute("rm -rf '" .. directory .. "' '" .. tokenizer_dir .. "'"))
print("PASS " .. device .. " OPT cached generation CLI and tokenizer/model loading")
