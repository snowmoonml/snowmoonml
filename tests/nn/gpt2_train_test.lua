-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local gpt2 = require("examples.gpt2.gpt2_model")
local train_module = require("examples.gpt2.train")
local files = require("snowmoon.core.checkpoint_file")

local device = arg[1] or "cpu"
local directory, tokenizer_dir, corpus, checkpoint, output = os.tmpname(), os.tmpname(),
    os.tmpname(), os.tmpname() .. ".chk", os.tmpname()
local checkpoint64_path, output64_dir = os.tmpname() .. ".chk64", os.tmpname()
local corpus2, tiny_corpus, relocated, bad_model, bad_tokenizer =
    os.tmpname(), os.tmpname(), os.tmpname(), os.tmpname(), os.tmpname()
for _, path in ipairs({ directory, tokenizer_dir, corpus, output, corpus2, tiny_corpus, relocated,
    bad_model, bad_tokenizer }) do
    os.remove(path)
end
os.remove(checkpoint)
os.remove(checkpoint64_path)
os.remove(output64_dir)
assert(os.execute("mkdir -p '" .. directory .. "' '" .. tokenizer_dir .. "' '" .. output .. "' '" .. output64_dir .. "'"))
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
write(tiny_corpus, "abcde")
local config = gpt2.config_from_hf({
    model_type = "gpt2", vocab_size = 7, n_positions = 6, n_ctx = 6,
    n_embd = 4, n_head = 2, n_layer = 1, n_inner = 8,
    activation_function = "gelu_new", layer_norm_epsilon = 1e-5,
    tie_word_embeddings = false, context = 6, resid_pdrop = 0, embd_pdrop = 0, attn_pdrop = 0,
})
local model = gpt2.new(config, device)
local tensors = {}
local function values(shape, offset)
    local count = 1
    for _, extent in ipairs(shape) do count = count * extent end
    local data = {}
    for index = 1, count do data[index] = ((index * 7 + offset) % 19 - 9) / 40 end
    return sm.tensor(data, shape, { device = "cpu", dtype = "float32" })
end
local offset = 1
local function put(key, shape) tensors[key] = values(shape, offset); offset = offset + 3 end
put("transformer.wte.weight", { 7, 4 })
put("transformer.wpe.weight", { 6, 4 })
for _, entry in ipairs({
    { "ln_1.weight", { 4 } }, { "ln_1.bias", { 4 } },
    { "ln_2.weight", { 4 } }, { "ln_2.bias", { 4 } },
    { "attn.c_attn.weight", { 4, 12 } }, { "attn.c_attn.bias", { 12 } },
    { "attn.c_proj.weight", { 4, 4 } }, { "attn.c_proj.bias", { 4 } },
    { "mlp.c_fc.weight", { 4, 8 } }, { "mlp.c_fc.bias", { 8 } },
    { "mlp.c_proj.weight", { 8, 4 } }, { "mlp.c_proj.bias", { 4 } },
}) do put("transformer.h.0." .. entry[1], entry[2]) end
put("transformer.ln_f.weight", { 4 })
put("transformer.ln_f.bias", { 4 })
put("lm_head.weight", { 7, 4 })
gpt2.load_hf_weights(model, tensors)
gpt2.save_pretrained(model, directory)

assert(train_module._next_random(123456789) == 231794730,
    "GPT-2 sampler must use exact integer recurrence")
do
    local seen, state = {}, 1
    for _ = 1, 4096 do
        state = train_module._next_random(state)
        seen[state % 1024] = true
    end
    local residues = 0
    for _ in pairs(seen) do residues = residues + 1 end
    assert(residues == 1024, "GPT-2 sampler residue coverage is incomplete")
end

local runner = arg[-1] or "luajit"
local function run_cli(extra, data, model_dir, tokenizer_override)
    local command = string.format(
        "%s examples/gpt2/train.lua --model '%s' --tokenizer-dir '%s' --data '%s' --device %s --batch-size 2 --context 4 --lr 0.01 --seed 7 %s 2>&1",
        runner, model_dir or directory, tokenizer_override or tokenizer_dir, data or corpus, device, extra or "")
    local handle = assert(io.popen(command, "r"))
    local result = handle:read("*a")
    handle:close()
    return result:find("step=", 1, true) ~= nil, result
end
local function train(extra, data, model_dir, tokenizer_override)
    local success, result = run_cli(extra, data, model_dir, tokenizer_override)
    assert(success, "GPT-2 training failed: " .. result)
    assert(result ~= "" and not result:find("traceback", 1, true), "GPT-2 training failed: " .. result)
    return result
end
local function train_fails(expected, extra, data, model_dir, tokenizer_override)
    local success, result = run_cli(extra, data, model_dir, tokenizer_override)
    assert(not success, "GPT-2 training unexpectedly succeeded: " .. result)
    assert(result:find(expected, 1, true), "expected '" .. expected .. "' in: " .. result)
end
local uninterrupted = train("--steps 4")
assert(uninterrupted:find("step=4 ", 1, true), uninterrupted)
local first = train("--steps 2 --checkpoint '" .. checkpoint .. "'")
assert(first:find("step=2 ", 1, true), first)
local resumed = train("--steps 4 --resume '" .. checkpoint .. "'")
assert(resumed == uninterrupted, "GPT-2 resumed training diverged: " .. resumed .. " vs " .. uninterrupted)
assert(os.execute("cp -R '" .. directory .. "' '" .. relocated .. "'"))
local moved = train("--steps 4 --resume '" .. checkpoint .. "'", corpus, relocated)
assert(moved == uninterrupted, "relocated GPT-2 resume diverged: " .. moved .. " vs " .. uninterrupted)
train_fails("training data identity mismatch", "--steps 4 --resume '" .. checkpoint .. "'", corpus2)
assert(os.execute("cp -R '" .. directory .. "' '" .. bad_model .. "'"))
assert(os.execute("sed -i.bak 's/\"activation_function\":\"gelu_new\"/\"activation_function\":\"gelu\"/' '"
    .. bad_model .. "/config.json'"))
train_fails("checkpoint model identity mismatch", "--steps 4 --resume '" .. checkpoint .. "'", corpus, bad_model)
assert(os.execute("cp -R '" .. tokenizer_dir .. "' '" .. bad_tokenizer .. "'"))
write(bad_tokenizer .. "/vocab.json",
    '{"<|endoftext|>":0,"a":1,"b":2,"c":3,"d":4,"e":5,"f":6,"g":7}')
train_fails("checkpoint tokenizer identity mismatch", "--steps 4 --resume '" .. checkpoint .. "'",
    corpus, nil, bad_tokenizer)
local tiny = train("--steps 1 --batch-size 1 --context 4 --seed 0", tiny_corpus)
assert(tiny:find("step=1 ", 1, true), tiny)
local saved_output = train("--steps 4 --batch-size 2 --output '" .. output .. "' --overwrite")
local output64 = train("--steps 4 --batch-size 2 --output '" .. output .. "' --overwrite")
assert(output64 == saved_output)
local restored = gpt2.from_pretrained(output, { device = device })
local weights = output .. "/model.safetensors"
local config_path = files.destination(output .. "/config.json")
local function contents(path)
    return files.with_file(path, "rb", function(handle) return assert(handle:read("*a")) end)
end
local before_weights, before_config = contents(weights), contents(config_path)
local write_atomic = files.atomic_write
files.atomic_write = function(path, ...)
    if path:sub(-12) == "/config.json" then error("injected GPT-2 config staging failure") end
    return write_atomic(path, ...)
end
local staged, problem = pcall(gpt2.save_pretrained, model, output, { overwrite = true })
files.atomic_write = write_atomic
assert(not staged and problem:find("injected GPT-2 config staging failure", 1, true))
assert(contents(weights) == before_weights and contents(config_path) == before_config,
    "failed GPT-2 config staging changed the old model directory")
local index = gpt2.save_pretrained(model, output, { overwrite = true, max_shard_size = 64 })
assert(index == output .. "/model.safetensors.index.json" and not files.exists(weights))
local sharded = gpt2.from_pretrained(output, { device = device })
local initial = gpt2.from_pretrained(directory, { device = device })
local probe_ids = sm.indices({ 1, 2, 3, 4 }, { 1, 4 }, { device = device })
assert((sharded(probe_ids) - model(probe_ids)):abs():max():get() == 0,
    "default loading should return the newly exported GPT-2 sharded weights")
local trained_logits = restored(probe_ids)
assert(trained_logits:isfinite():all():get())
assert((trained_logits - initial(probe_ids)):abs():max():get() > 1e-3,
    "exported GPT-2 output should contain trained weights")
local float64_uninterrupted = train("--precision float64 --steps 4 --batch-size 2")
local float64_first = train("--precision float64 --steps 2 --checkpoint '" .. checkpoint64_path .. "'")
local float64_resumed = train("--precision float64 --steps 4 --resume '" .. checkpoint64_path .. "'")
assert(float64_resumed == float64_uninterrupted,
    "GPT-2 float64 resumed training diverged: " .. float64_resumed .. " vs " .. float64_uninterrupted)
train_fails("checkpoint model identity mismatch", "--precision float32 --steps 4 --resume '" .. checkpoint64_path .. "'")
train_fails("--precision must be float32 or float64", "--precision bfloat16 --steps 1")
local float64_saved = train("--precision float64 --steps 4 --batch-size 2 --output '" .. output64_dir .. "' --overwrite")
assert(float64_saved == float64_uninterrupted)
local restored64 = gpt2.from_pretrained(output64_dir, { device = device })
assert(restored64.config.dtype == "float64")
local trained_logits64 = restored64(probe_ids)
assert(trained_logits64:dtype() == "float64" and trained_logits64:isfinite():all():get())
assert(os.execute("rm -rf '" .. directory .. "' '" .. tokenizer_dir .. "' '" .. output .. "' '" .. output64_dir .. "' '" .. corpus .. "' '" .. corpus2 .. "' '" .. tiny_corpus .. "' '" .. checkpoint .. "' '" .. checkpoint64_path .. "' '" .. relocated .. "' '" .. bad_model .. "' '" .. bad_tokenizer .. "'"))
print("PASS " .. device .. " GPT-2 training CLI, exact sampler/identity, bounds, device placement, precision resume parity, and model export")
