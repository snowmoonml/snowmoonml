-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local bert = require("examples.bert.bert_model")
local train_module = require("examples.bert.train_classifier")
local check = require("tests.check")
local files = require("snowmoon.core.checkpoint_file")

local device = arg[1] or "cpu"
local directory, tokenizer_dir, corpus, checkpoint, output = os.tmpname(), os.tmpname(),
    os.tmpname(), os.tmpname() .. ".chk", os.tmpname()
local checkpoint64, output64 = os.tmpname() .. ".chk64", os.tmpname()
local corpus2, relocated, bad_model, bad_tokenizer, bad_labels, bad_format = os.tmpname(), os.tmpname(),
    os.tmpname(), os.tmpname(), os.tmpname(), os.tmpname()
for _, path in ipairs({ directory, tokenizer_dir, corpus, output, output64, corpus2, relocated,
    bad_model, bad_tokenizer, bad_labels, bad_format }) do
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
write(corpus, "0\tabab\n1\tcdcd\n0\tefef\n1\tacac\n")
write(corpus2, "1\tcdcd\n0\tabab\n1\tefef\n0\tacac\n")
write(bad_labels, "2\tabab\n1\tcdcd\n")
write(bad_format, "not a labeled example\n")
local config = bert.config_from_hf({
    model_type = "bert", vocab_size = 7, hidden_size = 4, num_hidden_layers = 1,
    num_attention_heads = 2, intermediate_size = 8, max_position_embeddings = 6, context = 6,
    type_vocab_size = 2, pad_token_id = 0, layer_norm_eps = 1e-12, hidden_act = "gelu",
    hidden_dropout_prob = 0.2, attention_probs_dropout_prob = 0.2, dtype = "float32",
    seed = 31, num_labels = 2,
})
local model = bert.new_for_sequence_classification(config, device)
bert.save_pretrained(model, directory, { overwrite = true })
write(output .. "/config.json", "existing config")
check.fails("already exists; pass --overwrite", function() bert.save_pretrained(model, output) end)
assert(files.with_file(output .. "/config.json", "rb", function(file) return file:read("*a") end)
    == "existing config")
assert(not files.exists(output .. "/model.safetensors"))
assert(os.remove(output .. "/config.json"))
assert(train_module._next_random(123456789) == 231794730,
    "BERT classifier sampler must use exact integer recurrence")
do
    local samples = train_module.load_examples("0\tabab\n1\tcdcd\n", sm.tokenizer.from_pretrained(tokenizer_dir), 4)
    assert(#samples == 2 and samples[1].label == 0 and samples[2].label == 1)
    check.fails("label<TAB>text", function()
        train_module.load_examples("not a labeled example\n", sm.tokenizer.from_pretrained(tokenizer_dir), 4)
    end)
end

local runner = arg[-1] or "luajit"
local function run_cli(extra, data, model_dir, tokenizer_override)
    local command = string.format(
        "%s examples/bert/train_classifier.lua --model '%s' --tokenizer-dir '%s' --data '%s' --device %s --batch-size 2 --context 4 --lr 0.01 --seed 7 %s 2>&1",
        runner, model_dir or directory, tokenizer_override or tokenizer_dir, data or corpus, device, extra or "")
    local handle = assert(io.popen(command, "r"))
    local result = handle:read("*a")
    handle:close()
    return result:find("step=", 1, true) ~= nil, result
end
local function train(extra, data, model_dir, tokenizer_override)
    local success, result = run_cli(extra, data, model_dir, tokenizer_override)
    assert(success, "BERT classifier training failed: " .. result)
    assert(result ~= "" and not result:find("traceback", 1, true),
        "BERT classifier training failed: " .. result)
    return result
end
local function train_fails(expected, extra, data, model_dir, tokenizer_override)
    local success, result = run_cli(extra, data, model_dir, tokenizer_override)
    assert(not success, "BERT classifier training unexpectedly succeeded: " .. result)
    assert(result:find(expected, 1, true), "expected '" .. expected .. "' in: " .. result)
end
local uninterrupted_path, resumed_path = checkpoint .. ".uninterrupted", checkpoint .. ".resumed"
local uninterrupted = train("--steps 4 --checkpoint '" .. uninterrupted_path .. "'")
assert(uninterrupted:find("step=4 ", 1, true), uninterrupted)
local first = train("--steps 2 --checkpoint '" .. checkpoint .. "'")
assert(first:find("step=2 ", 1, true), first)
local resumed = train("--steps 4 --resume '" .. checkpoint .. "' --checkpoint '" .. resumed_path .. "'")
assert(resumed == uninterrupted, "BERT classifier resumed training diverged: " .. resumed
    .. " vs " .. uninterrupted)
local function contents(path)
    return files.with_file(path, "rb", function(file) return assert(file:read("*a")) end)
end
assert(contents(resumed_path) == contents(uninterrupted_path),
    "BERT classifier resumed checkpoint bytes diverged")
assert(os.remove(uninterrupted_path))
assert(os.remove(resumed_path))
assert(os.execute("cp -R '" .. directory .. "' '" .. relocated .. "'"))
local moved = train("--steps 4 --resume '" .. checkpoint .. "'", corpus, relocated)
assert(moved == uninterrupted, "relocated BERT classifier resume diverged: " .. moved .. " vs " .. uninterrupted)
train_fails("training data identity mismatch", "--steps 4 --resume '" .. checkpoint .. "'", corpus2)
assert(os.execute("cp -R '" .. directory .. "' '" .. bad_model .. "'"))
assert(os.execute("sed -i.bak 's/\"hidden_act\":\"gelu\"/\"hidden_act\":\"relu\"/' '"
    .. bad_model .. "/config.json'"))
train_fails("checkpoint model identity mismatch", "--steps 4 --resume '" .. checkpoint .. "'", corpus, bad_model)
assert(os.execute("cp -R '" .. tokenizer_dir .. "' '" .. bad_tokenizer .. "'"))
write(bad_tokenizer .. "/vocab.json",
    '{"<|endoftext|>":0,"a":1,"b":2,"c":3,"d":4,"e":5,"f":6,"g":7}')
train_fails("checkpoint tokenizer identity mismatch", "--steps 4 --resume '" .. checkpoint .. "'",
    corpus, nil, bad_tokenizer)
train_fails("outside the model num_labels range", "--steps 1", bad_labels)
train_fails("classifier data line must be", "--steps 1", bad_format)
local empty = os.tmpname()
train_fails("classifier data must contain at least one example", "--steps 1", empty)
os.remove(empty)
local saved_output = train("--steps 4 --batch-size 2 --output '" .. output .. "' --overwrite")
local repeated_output = train("--steps 4 --batch-size 2 --output '" .. output .. "' --overwrite")
assert(repeated_output == saved_output)
local restored = bert.from_pretrained(output, { device = device })
assert(restored._sequence_classification == true and restored.config.num_labels == 2)
local initial = bert.from_pretrained(directory, { device = device })
local probe_ids = sm.indices({ 1, 2, 3, 4 }, { 1, 4 }, { device = device })
local trained_logits = restored(probe_ids)
assert(trained_logits:shape()[1] == 1 and trained_logits:shape()[2] == 2)
assert(trained_logits:isfinite():all():get())
assert((trained_logits - initial(probe_ids)):abs():max():get() > 1e-3,
    "exported BERT classifier output should contain trained weights")
local float64_uninterrupted = train("--precision float64 --steps 4 --batch-size 2")
local float64_first = train("--precision float64 --steps 2 --checkpoint '" .. checkpoint64 .. "'")
local float64_resumed = train("--precision float64 --steps 4 --resume '" .. checkpoint64 .. "'")
assert(float64_resumed == float64_uninterrupted,
    "BERT classifier float64 resumed training diverged: " .. float64_resumed .. " vs " .. float64_uninterrupted)
train_fails("checkpoint model identity mismatch", "--precision float32 --steps 4 --resume '"
    .. checkpoint64 .. "'")
train_fails("--precision must be float32 or float64", "--precision bfloat16 --steps 1")
local float64_saved = train("--precision float64 --steps 4 --batch-size 2 --output '"
    .. output64 .. "' --overwrite")
assert(float64_saved == float64_uninterrupted)
local restored64 = bert.from_pretrained(output64, { device = device })
assert(restored64.config.dtype == "float64" and restored64.config.context == 4)
assert(restored64(probe_ids):dtype() == "float64" and restored64(probe_ids):isfinite():all():get())
assert(os.execute("rm -rf '" .. directory .. "' '" .. tokenizer_dir .. "' '" .. output .. "' '"
    .. output64 .. "' '" .. corpus .. "' '" .. corpus2 .. "' '" .. checkpoint .. "' '"
    .. checkpoint64 .. "' '" .. relocated .. "' '" .. bad_model .. "' '" .. bad_tokenizer .. "' '"
    .. bad_labels .. "' '" .. bad_format .. "'"))
print("PASS " .. device .. " BERT classifier training CLI, exact sampler/identity, padding, precision resume parity, and export")
