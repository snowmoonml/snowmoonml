-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local distilbert = require("examples.bert.distilbert_model")
local check = require("tests.check")
local files = require("snowmoon.core.checkpoint_file")

local device = arg[1] or "cpu"
local directory, tokenizer_dir, corpus, checkpoint, output = os.tmpname(), os.tmpname(),
    os.tmpname(), os.tmpname() .. ".chk", os.tmpname()
local corpus2, output64 = os.tmpname(), os.tmpname()
for _, path in ipairs({ directory, tokenizer_dir, corpus, output, corpus2, output64 }) do os.remove(path) end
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
local config = distilbert.config_from_hf({
    model_type = "distilbert", vocab_size = 7, n_layers = 1, n_heads = 2, dim = 4,
    hidden_dim = 8, max_position_embeddings = 6, context = 6, dropout = 0.1,
    attention_dropout = 0.1, seq_classif_dropout = 0.2, activation = "gelu",
    pad_token_id = 0, num_labels = 2, dtype = "float32", seed = 41,
})
local model = distilbert.new_for_sequence_classification(config, device)
distilbert.save_pretrained(model, directory, { overwrite = true })
local runner = arg[-1] or "luajit"
local function run_cli(extra, data)
    local command = string.format(
        "%s examples/bert/train_classifier.lua --model '%s' --tokenizer-dir '%s' --data '%s' --device %s --batch-size 2 --context 4 --lr 0.01 --seed 7 %s 2>&1",
        runner, directory, tokenizer_dir, data or corpus, device, extra or "")
    local handle = assert(io.popen(command, "r"))
    local result = handle:read("*a")
    handle:close()
    return result:find("step=", 1, true) ~= nil, result
end
local function train(extra, data)
    local success, result = run_cli(extra, data)
    assert(success, "DistilBERT classifier training failed: " .. result)
    assert(result ~= "" and not result:find("traceback", 1, true),
        "DistilBERT classifier training failed: " .. result)
    return result
end
local uninterrupted = train("--steps 4")
local first = train("--steps 2 --checkpoint '" .. checkpoint .. "'")
assert(first:find("step=2 ", 1, true), first)
local resumed = train("--steps 4 --resume '" .. checkpoint .. "'")
assert(resumed == uninterrupted, "DistilBERT classifier resumed training diverged: " .. resumed
    .. " vs " .. uninterrupted)
local failed, mismatch = run_cli("--steps 4 --resume '" .. checkpoint .. "'", corpus2)
assert(not failed and mismatch:find("training data identity mismatch", 1, true), mismatch)
local saved = train("--steps 4 --batch-size 2 --output '" .. output .. "' --overwrite")
assert(saved == uninterrupted)
local restored = distilbert.from_pretrained(output, { device = device })
assert(restored._sequence_classification == true and restored.config.num_labels == 2)
local probe_ids = sm.indices({ 1, 2, 3, 4 }, { 1, 4 }, { device = device })
assert(restored(probe_ids):shape()[2] == 2 and restored(probe_ids):isfinite():all():get())
local float64 = train("--precision float64 --steps 4 --batch-size 2 --output '" .. output64 .. "' --overwrite")
assert(float64:find("loss=", 1, true))
local restored64 = distilbert.from_pretrained(output64, { device = device })
assert(restored64.config.dtype == "float64" and restored64.config.context == 4)
assert(restored64(probe_ids):dtype() == "float64")
assert(os.execute("rm -rf '" .. directory .. "' '" .. tokenizer_dir .. "' '" .. output .. "' '"
    .. output64 .. "' '" .. corpus .. "' '" .. corpus2 .. "' '" .. checkpoint .. "'"))
print("PASS " .. device .. " DistilBERT classifier training CLI, checkpoint resume/identity, and FP64 export")
