-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local llama = require("examples.llama.llama_model")

local device = arg[1] or "cpu"
local runner = arg[-1] or "luajit"
local tokenizer_dir = os.tmpname()
os.remove(tokenizer_dir)
assert(os.execute("mkdir -p '" .. tokenizer_dir .. "'"))
local function write(path, content)
    local file = assert(io.open(path, "wb"))
    assert(file:write(content))
    assert(file:close())
end
write(tokenizer_dir .. "/vocab.json",
    '{"<|endoftext|>":0,"a":1,"b":2,"c":3,"d":4,"e":5,"f":6}')
write(tokenizer_dir .. "/merges.txt", "#version: 0.2\n")

local function run_cli(command)
    local handle = assert(io.popen(command .. " 2>&1", "r"))
    local output = handle:read("*a")
    handle:close()
    return output
end

for _, kind in ipairs({ "qwen2", "mistral" }) do
    local root = os.tmpname()
    local directory, output_dir, checkpoint, output_run = root .. "-model", root .. "-output",
        root .. "-checkpoint", root .. "-trained"
    local corpus, corpus2 = root .. "-corpus", root .. "-corpus2"
    for _, path in ipairs({ root, directory, output_dir, output_run }) do os.remove(path) end
    os.remove(checkpoint)
    assert(os.execute("mkdir -p '" .. directory .. "' '" .. output_dir .. "' '" .. output_run .. "'"))
    write(corpus, "abcdefabcdefabcdefabcdefabcdef")
    write(corpus2, "bcdefabcdefabcdefabcdefabcdefa")
    local raw = {
        model_type = kind, vocab_size = 7, hidden_size = 4, num_attention_heads = 2,
        num_key_value_heads = 1, head_dim = 2, intermediate_size = 6, num_hidden_layers = 1,
        max_position_embeddings = 6, context = 6, rms_norm_eps = 1e-5, rope_theta = 10000,
        hidden_act = "silu", tie_word_embeddings = false, dtype = "float32", seed = 41,
    }
    if kind == "qwen2" then raw.use_sliding_window = false else raw.sliding_window = 4 end
    local model = llama.new(llama.config_from_hf(raw), "cpu")
    llama.save_pretrained(model, directory, { overwrite = true })
    local function train(extra, data)
        return run_cli(string.format(
            "%s examples/llama/train.lua --model '%s' --tokenizer-dir '%s' --data '%s' --device %s --batch-size 2 --context 4 --lr 0.01 --seed 7 %s",
            runner, directory, tokenizer_dir, data or corpus, device, extra or ""))
    end
    local uninterrupted = train("--steps 4")
    assert(uninterrupted:find("step=4 ", 1, true), kind .. " training failed: " .. uninterrupted)
    local first = train("--steps 2 --checkpoint '" .. checkpoint .. "'")
    assert(first:find("step=2 ", 1, true), kind .. " checkpoint training failed: " .. first)
    local resumed = train("--steps 4 --resume '" .. checkpoint .. "'")
    assert(resumed == uninterrupted, kind .. " resumed training diverged: " .. resumed .. " vs " .. uninterrupted)
    local mismatch = train("--steps 4 --resume '" .. checkpoint .. "'", corpus2)
    assert(mismatch:find("training data identity mismatch", 1, true), mismatch)
    local exported = train("--steps 4 --output '" .. output_dir .. "' --overwrite")
    assert(exported == uninterrupted)
    local restored = llama.from_pretrained(output_dir, { device = "cpu" })
    assert(restored.config.model_type == kind)
    if kind == "qwen2" then
        assert(restored.config.projection_bias.q == true and restored.config.projection_bias.o == false)
    else
        assert(restored.config.projection_bias.q == false)
    end
    local probe = sm.indices({ 1, 2, 3, 4 }, { 1, 4 }, { device = "cpu" })
    assert(restored(probe):isfinite():all():get())
    local generated = run_cli(string.format(
        "%s examples/llama/generate.lua --model '%s' --tokenizer-dir '%s' --prompt a --max-new-tokens 2 --temperature 0 --device %s",
        runner, output_dir, tokenizer_dir, device))
    assert(generated ~= "" and not generated:find("traceback", 1, true)
        and generated:sub(1, 1) == "a", kind .. " generation failed: " .. generated)
    assert(os.execute("rm -rf '" .. directory .. "' '" .. output_dir .. "' '" .. output_run
        .. "' '" .. corpus .. "' '" .. corpus2 .. "' '" .. checkpoint .. "'"))
end
assert(os.execute("rm -rf '" .. tokenizer_dir .. "'"))
print("PASS " .. device .. " Qwen2/Mistral training/resume/export and cached generation CLI integration")
