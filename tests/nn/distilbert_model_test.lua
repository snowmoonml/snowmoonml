-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local distilbert = require("examples.bert.distilbert_model")
local check = require("tests.check")
local fixture = require("tests.fixtures.distilbert_reference")
local files = require("snowmoon.core.checkpoint_file")

return function(device)
    local function tensor(values, shape, dtype)
        return sm.tensor(values, shape, { device = device, dtype = dtype or "float64" })
    end
    local config = distilbert.config_from_hf(fixture.config)
    assert(config.hidden_size == 4 and config.num_hidden_layers == 1 and config.num_attention_heads == 2)
    local base = distilbert.new(config, device)
    local base_tensors = {}
    for key, entry in pairs(fixture.tensors) do
        base_tensors[key] = tensor(entry.values, entry.shape)
    end
    distilbert.load_hf_weights(base, base_tensors)
    local ids = sm.indices(fixture.inputs.ids, { 2, 2 }, { device = device })
    local mask = tensor(fixture.inputs.attention_mask, { 2, 2 })
    local sequence = base(ids, { attention_mask = mask })
    assert(sequence:dtype() == "float64")
    check.tensor(sequence, fixture.expected.sequence.shape, fixture.expected.sequence.values, 1e-10)

    local classifier_config = distilbert.config_from_hf(fixture.config)
    classifier_config.num_labels = fixture.config.num_labels
    local classifier = distilbert.new_for_sequence_classification(classifier_config, device)
    local classifier_tensors = {}
    for key, value in pairs(base_tensors) do classifier_tensors["distilbert." .. key] = value end
    for key, entry in pairs(fixture.head_tensors) do
        classifier_tensors[key] = tensor(entry.values, entry.shape)
    end
    distilbert.load_hf_weights(classifier, classifier_tensors)
    local logits, pooled = classifier(ids, { attention_mask = mask })
    assert(logits:dtype() == "float64" and pooled:dtype() == "float64")
    check.tensor(logits, fixture.expected.logits.shape, fixture.expected.logits.values, 1e-10)
    check.tensor(pooled, { 2, 4 }, {
        fixture.expected.sequence.values[1], fixture.expected.sequence.values[2],
        fixture.expected.sequence.values[3], fixture.expected.sequence.values[4],
        fixture.expected.sequence.values[9], fixture.expected.sequence.values[10],
        fixture.expected.sequence.values[11], fixture.expected.sequence.values[12],
    }, 1e-10)

    local roundtrip = distilbert.new(config, device)
    distilbert.load_hf_weights(roundtrip, distilbert.hf_tensors(base))
    local sequence2 = roundtrip(ids, { attention_mask = mask })
    assert((sequence2 - sequence):abs():max():get() <= 1e-12)

    local directory = os.tmpname()
    os.remove(directory)
    assert(os.execute("mkdir -p '" .. directory .. "'"))
    local config_path = directory .. "/config.json"
    files.with_file(config_path, "wb", function(file) assert(file:write("existing config")) end)
    check.fails("already exists; pass --overwrite", function() distilbert.save_pretrained(classifier, directory) end)
    assert(files.with_file(config_path, "rb", function(file) return file:read("*a") end) == "existing config")
    assert(not files.exists(directory .. "/model.safetensors"))
    classifier.config.architectures = { "DistilBertModel" }
    distilbert.save_pretrained(classifier, directory, { overwrite = true })
    local loaded = distilbert.from_pretrained(directory, { device = device })
    local loaded_logits, loaded_pooled = loaded(ids, { attention_mask = mask })
    assert((loaded_logits - logits):abs():max():get() <= 1e-12)
    assert((loaded_pooled - pooled):abs():max():get() <= 1e-12)
    local f32 = distilbert.from_pretrained(directory, { device = device, dtype = "float32" })
    assert(f32(ids, { attention_mask = mask:cast("float32") }):dtype() == "float32")
    assert(os.execute("rm -rf '" .. directory .. "'"))

    local compiled_base = sm.jit(base)
    assert((compiled_base(ids) - base(ids)):abs():max():get() <= 1e-10)
    local compiled_classifier = sm.jit(classifier)
    assert((compiled_classifier(ids) - classifier(ids)):abs():max():get() <= 1e-10)

    base:zero_grad()
    sequence:sum():backward()
    for _, parameter in ipairs(base:parameters()) do
        assert(parameter.grad and parameter.grad:dtype() == "float64"
            and parameter.grad:isfinite():all():get(), "DistilBERT parameter gradient")
    end
    classifier:zero_grad()
    logits:sum():backward()
    assert(classifier.classifier.weight.grad:dtype() == "float64"
        and classifier.pre_classifier.weight.grad:dtype() == "float64")

    local sinusoidal_config = distilbert.config_from_hf(fixture.config)
    sinusoidal_config.sinusoidal_pos_embds = true
    local sinusoidal = distilbert.new(sinusoidal_config, device)
    local position = sinusoidal.embeddings.position_embeddings.weight
    assert(position:get(1, 1) == 0 and math.abs(position:get(1, 2) - 1) < 1e-12)
    assert(math.abs(position:get(2, 1) - math.sin(1)) < 1e-12
        and math.abs(position:get(2, 2) - math.cos(1)) < 1e-12)

    check.fails("expected a distilbert HuggingFace config", function()
        distilbert.config_from_hf({ model_type = "bert" })
    end)
    check.fails("missing HF DistilBERT tensor", function()
        local missing = {}
        for key, value in pairs(base_tensors) do
            if key ~= "embeddings.LayerNorm.bias" then missing[key] = value end
        end
        distilbert.load_hf_weights(distilbert.new(config, device), missing)
    end)
    check.fails("unexpected HF DistilBERT tensor", function()
        local extra = {}
        for key, value in pairs(classifier_tensors) do extra[key] = value end
        extra.extra = tensor({ 1 }, { 1 })
        distilbert.load_hf_weights(distilbert.new_for_sequence_classification(classifier_config, device), extra)
    end)
    check.fails("unknown DistilBERT forward option", function()
        base(ids, { extra = true })
    end)
    check.fails("DistilBERT attention_mask", function()
        base(ids, { attention_mask = tensor({ 1 }, { 1 }) })
    end)
    print("PASS " .. device .. " DistilBERT encoder/classifier NumPy parity, masks, HF mapping, persistence, float64 JIT, and gradients")
end
