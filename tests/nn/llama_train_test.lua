-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local llama = require("examples.llama.llama_model")
local train_module = require("examples.llama.train")
local files = require("snowmoon.core.checkpoint_file")
local check = require("tests.check")

local device = arg[1] or "cpu"
local directory, tokenizer_dir, corpus, checkpoint, output = os.tmpname(), os.tmpname(),
    os.tmpname(), os.tmpname() .. ".chk", os.tmpname()
local checkpoint64, output64 = os.tmpname() .. ".chk64", os.tmpname()
local corpus2, relocated, bad_model, bad_tokenizer = os.tmpname(), os.tmpname(), os.tmpname(), os.tmpname()
for _, path in ipairs({ directory, tokenizer_dir, corpus, output, output64, corpus2, relocated,
    bad_model, bad_tokenizer }) do
    os.remove(path)
end
os.remove(checkpoint)
os.remove(checkpoint64)
assert(os.execute("mkdir -p '" .. directory .. "' '" .. tokenizer_dir .. "' '" .. output .. "' '"
    .. output64 .. "'"))
local function write(path, content)
    local file = assert(io.open(path, "wb"))
    assert(file:write(content))
    assert(file:close())
end
write(tokenizer_dir .. "/vocab.json",
    '{"<|endoftext|>":0,"a":1,"b":2,"c":3,"d":4,"e":5,"f":6}')
write(tokenizer_dir .. "/merges.txt", "#version: 0.2\n")
write(corpus, "abcdefabcdefabcdefabcdefabcdef")
write(corpus2, "bcdefabcdefabcdefabcdefabcdefa")
local config = llama.config_from_hf({
    model_type = "llama", vocab_size = 7, hidden_size = 4, num_attention_heads = 2,
    num_key_value_heads = 1, head_dim = 2, intermediate_size = 8, num_hidden_layers = 1,
    max_position_embeddings = 6, context = 6, rms_norm_eps = 1e-5, rope_theta = 10000,
    tie_word_embeddings = false, dtype = "float32",
})
local model = llama.new(config, device)
llama.save_pretrained(model, directory, { overwrite = true })
write(output .. "/config.json", "existing config")
check.fails("already exists; pass --overwrite", function() llama.save_pretrained(model, output) end)
assert(files.with_file(output .. "/config.json", "rb", function(file) return file:read("*a") end)
    == "existing config")
assert(not files.exists(output .. "/model.safetensors"))
assert(os.remove(output .. "/config.json"))
assert(os.execute("mkdir '" .. output .. "/config.json'"))
check.fails("Llama output path is a directory", function()
    llama.save_pretrained(model, output, { overwrite = true })
end)
assert(not files.exists(output .. "/model.safetensors"))
assert(os.remove(output .. "/config.json"))
assert(train_module._next_random(123456789) == 231794730,
    "Llama sampler must use exact integer recurrence")
do
    local seen, state = {}, 1
    for _ = 1, 4096 do
        state = train_module._next_random(state)
        seen[state % 1024] = true
    end
    local residues = 0
    for _ in pairs(seen) do residues = residues + 1 end
    assert(residues == 1024, "Llama sampler residue coverage is incomplete")
end

local runner = arg[-1] or "luajit"
local function run_cli(extra, data, model_dir, tokenizer_override)
    local command = string.format(
        "%s examples/llama/train.lua --model '%s' --tokenizer-dir '%s' --data '%s' --device %s --batch-size 2 --context 4 --lr 0.01 --seed 7 %s 2>&1",
        runner, model_dir or directory, tokenizer_override or tokenizer_dir, data or corpus, device, extra or "")
    local handle = assert(io.popen(command, "r"))
    local result = handle:read("*a")
    handle:close()
    return result:find("step=", 1, true) ~= nil, result
end
local function train(extra, data, model_dir, tokenizer_override)
    local success, result = run_cli(extra, data, model_dir, tokenizer_override)
    assert(success, "Llama training failed: " .. result)
    assert(result ~= "" and not result:find("traceback", 1, true), "Llama training failed: " .. result)
    return result
end
local function train_fails(expected, extra, data, model_dir, tokenizer_override)
    local success, result = run_cli(extra, data, model_dir, tokenizer_override)
    assert(not success, "Llama training unexpectedly succeeded: " .. result)
    assert(result:find(expected, 1, true), "expected '" .. expected .. "' in: " .. result)
end
local uninterrupted = train("--steps 4")
assert(uninterrupted:find("step=4 ", 1, true), uninterrupted)
local first = train("--steps 2 --checkpoint '" .. checkpoint .. "'")
assert(first:find("step=2 ", 1, true), first)
local resumed = train("--steps 4 --resume '" .. checkpoint .. "'")
assert(resumed == uninterrupted, "Llama resumed training diverged: " .. resumed .. " vs " .. uninterrupted)
assert(os.execute("cp -R '" .. directory .. "' '" .. relocated .. "'"))
local moved = train("--steps 4 --resume '" .. checkpoint .. "'", corpus, relocated)
assert(moved == uninterrupted, "relocated Llama resume diverged: " .. moved .. " vs " .. uninterrupted)
train_fails("training data identity mismatch", "--steps 4 --resume '" .. checkpoint .. "'", corpus2)
assert(os.execute("cp -R '" .. directory .. "' '" .. bad_model .. "'"))
assert(os.execute("sed -i.bak 's/\"rope_theta\":10000/\"rope_theta\":20000/' '" .. bad_model .. "/config.json'"))
train_fails("checkpoint model identity mismatch", "--steps 4 --resume '" .. checkpoint .. "'", corpus, bad_model)
assert(os.execute("cp -R '" .. tokenizer_dir .. "' '" .. bad_tokenizer .. "'"))
write(bad_tokenizer .. "/vocab.json",
    '{"<|endoftext|>":0,"a":1,"b":2,"c":3,"d":4,"e":5,"f":6,"g":7}')
train_fails("checkpoint tokenizer identity mismatch", "--steps 4 --resume '" .. checkpoint .. "'",
    corpus, nil, bad_tokenizer)
local saved_output = train("--steps 4 --batch-size 2 --output '" .. output .. "' --overwrite")
local repeated_output = train("--steps 4 --batch-size 2 --output '" .. output .. "' --overwrite")
assert(repeated_output == saved_output)
local restored = llama.from_pretrained(output, { device = device })
assert(restored.config.context == 4, "Llama export did not preserve the training context")
local initial = llama.from_pretrained(directory, { device = device, context = 4 })
local probe_ids = sm.indices({ 1, 2, 3, 4 }, { 1, 4 }, { device = device })
local trained_logits = restored(probe_ids)
assert(trained_logits:isfinite():all():get())
assert((trained_logits - initial(probe_ids)):abs():max():get() > 1e-3,
    "exported Llama output should contain trained weights")
local float64_uninterrupted = train("--precision float64 --steps 4 --batch-size 2")
local float64_first = train("--precision float64 --steps 2 --checkpoint '" .. checkpoint64 .. "'")
local float64_resumed = train("--precision float64 --steps 4 --resume '" .. checkpoint64 .. "'")
assert(float64_resumed == float64_uninterrupted,
    "Llama float64 resumed training diverged: " .. float64_resumed .. " vs " .. float64_uninterrupted)
train_fails("checkpoint model identity mismatch", "--precision float32 --steps 4 --resume '" .. checkpoint64 .. "'")
train_fails("--precision must be float32 or float64", "--precision bfloat16 --steps 1")
local float64_saved = train("--precision float64 --steps 4 --batch-size 2 --output '" .. output64 .. "' --overwrite")
assert(float64_saved == float64_uninterrupted)
local restored64 = llama.from_pretrained(output64, { device = device })
assert(restored64.config.dtype == "float64" and restored64.config.context == 4)
assert(restored64(probe_ids):dtype() == "float64" and restored64(probe_ids):isfinite():all():get())
assert(os.execute("rm -rf '" .. directory .. "' '" .. tokenizer_dir .. "' '" .. output .. "' '" .. output64
    .. "' '" .. corpus .. "' '" .. corpus2 .. "' '" .. checkpoint .. "' '" .. checkpoint64 .. "' '"
    .. relocated .. "' '" .. bad_model .. "' '" .. bad_tokenizer .. "'"))
print("PASS " .. device .. " Llama training CLI, exact sampler/identity, bounds, precision resume parity, and model export")
