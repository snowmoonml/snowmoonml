-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local bert = require("examples.bert.bert_model")
local check = require("tests.check")
local fixture = require("tests.fixtures.bert_reference")
local classifier_fixture = require("tests.fixtures.bert_classifier_reference")
local token_fixture = require("tests.fixtures.bert_token_reference")
local qa_fixture = require("tests.fixtures.bert_qa_reference")

return function(device)
    local function tensor(values, shape, dtype)
        return sm.tensor(values, shape, { device = device, dtype = dtype or "float64" })
    end
    local config = bert.config_from_hf(fixture.config)
    assert(config.dtype == "float64" and config.type_vocab_size == 2)
    local model = bert.new(config, device)
    local tensors = {}
    for key, entry in pairs(fixture.tensors) do
        tensors[key] = tensor(entry.values, entry.shape)
    end
    bert.load_hf_weights(model, tensors)
    local function flatten(values, result)
        result = result or {}
        for _, value in ipairs(values) do
            if type(value) == "table" then flatten(value, result) else result[#result + 1] = value end
        end
        return result
    end
    local ids = sm.indices(flatten(fixture.inputs.ids), { 2, 2 }, { device = device })
    local types = sm.indices(flatten(fixture.inputs.token_type_ids), { 2, 2 }, { device = device })
    local positions = sm.indices(flatten(fixture.inputs.position_ids), { 2, 2 }, { device = device })
    local mask = tensor(flatten(fixture.inputs.attention_mask), { 2, 2, 2 })
    local sequence, pooled = model(ids, {
        attention_mask = mask, token_type_ids = types, position_ids = positions,
    })
    assert(sequence:dtype() == "float64" and pooled:dtype() == "float64")
    check.tensor(sequence, fixture.expected.sequence.shape, fixture.expected.sequence.values, 1e-10)
    check.tensor(pooled, fixture.expected.pooled.shape, fixture.expected.pooled.values, 1e-10)

    -- HF tensor mapping roundtrip and pretrained directory persistence.
    local roundtrip = bert.new(config, device)
    bert.load_hf_weights(roundtrip, bert.hf_tensors(model))
    local sequence2, pooled2 = roundtrip(ids, {
        attention_mask = mask, token_type_ids = types, position_ids = positions,
    })
    assert((sequence2 - sequence):abs():max():get() <= 1e-12)
    assert((pooled2 - pooled):abs():max():get() <= 1e-12)
    local directory = os.tmpname()
    os.remove(directory)
    assert(os.execute("mkdir -p '" .. directory .. "'"))
    bert.save_pretrained(model, directory, { overwrite = true })
    local loaded = bert.from_pretrained(directory, { device = device })
    local sequence3, pooled3 = loaded(ids, {
        attention_mask = mask, token_type_ids = types, position_ids = positions,
    })
    assert(sequence3:dtype() == "float64")
    assert((sequence3 - sequence):abs():max():get() <= 1e-12)
    assert((pooled3 - pooled):abs():max():get() <= 1e-12)
    local f32 = bert.from_pretrained(directory, { device = device, dtype = "float32" })
    assert(f32.embeddings.word_embeddings.weight:dtype() == "float32")
    assert(f32(ids, { attention_mask = mask:cast("float32"), token_type_ids = types,
        position_ids = positions }):dtype() == "float32")
    assert(os.execute("rm -rf '" .. directory .. "'"))

    -- JIT compiled forward and float64 gradients.
    local baseline_sequence, baseline_pooled = model(ids)
    local compiled = sm.jit(model)
    local js, jp = compiled(ids)
    assert((js - baseline_sequence):abs():max():get() <= 1e-12)
    assert((jp - baseline_pooled):abs():max():get() <= 1e-12)
    model:zero_grad()
    local loss = sequence:sum() + pooled:sum()
    loss:backward()
    for _, parameter in ipairs(model:parameters()) do
        assert(parameter.grad and parameter.grad:dtype() == "float64"
            and parameter.grad:isfinite():all():get(), "BERT parameter gradient")
    end

    -- Key-padding mask blocks a padded token as both query and key.
    local padded_ids = sm.indices({ 1, 2, 5, 1, 2, 3 }, { 2, 3 }, { device = device })
    local padded_types = sm.indices({ 1, 1, 1, 1, 1, 1 }, { 2, 3 }, { device = device })
    local padded_positions = sm.indices({ 1, 2, 3, 1, 2, 3 }, { 2, 3 }, { device = device })
    local padding = tensor({ 0, 0, 1, 0, 0, 1 }, { 2, 3 })
    local padded_sequence = model(padded_ids, {
        attention_mask = padding, token_type_ids = padded_types, position_ids = padded_positions,
    })
    local short_sequence = model(sm.indices({ 1, 2, 1, 2 }, { 2, 2 }, { device = device }), {
        token_type_ids = sm.indices({ 1, 1, 1, 1 }, { 2, 2 }, { device = device }),
        position_ids = sm.indices({ 1, 2, 1, 2 }, { 2, 2 }, { device = device }),
    })
    assert((padded_sequence:slice(2, 1, 2) - short_sequence):abs():max():get() <= 1e-10)
    assert(padded_sequence:isfinite():all():get())

    -- BertForMaskedLM prediction head, tied decoder, and MLM persistence.
    local mlm = bert.new_mlm(config, device)
    local mlm_tensors = bert.hf_tensors(model)
    mlm_tensors["cls.predictions.transform.dense.weight"] =
        tensor({ 0.1, 0.2, -0.1, 0.3, 0.4, -0.2, 0.5, -0.4, -0.3, 0.6, 0.2, 0.1, 0.7, -0.5, 0.3, -0.6 }, { 4, 4 })
    mlm_tensors["cls.predictions.transform.dense.bias"] = tensor({ 0.1, -0.2, 0.3, -0.4 }, { 4 })
    mlm_tensors["cls.predictions.transform.LayerNorm.weight"] = tensor({ 1, 1, 1, 1 }, { 4 })
    mlm_tensors["cls.predictions.transform.LayerNorm.bias"] = tensor({ 0, 0, 0, 0 }, { 4 })
    mlm_tensors["cls.predictions.bias"] = tensor({ 0.2, -0.1, 0.3, 0.05, -0.15 }, { 5 })
    mlm_tensors["cls.predictions.decoder.weight"] = mlm_tensors["embeddings.word_embeddings.weight"]
    bert.load_hf_weights(mlm, mlm_tensors)
    local logits, hidden = mlm(ids, { attention_mask = mask, token_type_ids = types, position_ids = positions })
    assert(logits:dtype() == "float64" and hidden:dtype() == "float64")
    assert(table.concat(logits:shape(), "x") == "2x2x5")
    assert(logits:isfinite():all():get())
    local mlm_loss = sm.nn.cross_entropy(logits:reshape({ 4, 5 }),
        sm.indices({ 2, 3, 4, 1 }, { 4 }, { device = device }))
    mlm:zero_grad()
    mlm_loss:backward()
    assert(mlm.predictions_bias.grad and mlm.predictions_bias.grad:dtype() == "float64")
    assert(mlm.transform.dense.weight.grad and mlm.transform.dense.weight.grad:dtype() == "float64")
    local mlm_directory = os.tmpname()
    os.remove(mlm_directory)
    assert(os.execute("mkdir -p '" .. mlm_directory .. "'"))
    bert.save_pretrained(mlm, mlm_directory, { overwrite = true })
    local mlm_loaded = bert.from_pretrained(mlm_directory, { device = device })
    local loaded_logits = mlm_loaded(ids, {
        attention_mask = mask, token_type_ids = types, position_ids = positions,
    })
    assert((loaded_logits - logits):abs():max():get() <= 1e-12)
    assert(os.execute("rm -rf '" .. mlm_directory .. "'"))

    -- BertForSequenceClassification pooler/classifier head and HF persistence.
    do
        local classifier_config = bert.config_from_hf(fixture.config)
        classifier_config.num_labels = classifier_fixture.num_labels
        local classifier = bert.new_for_sequence_classification(classifier_config, device)
        local classifier_tensors = {}
        for key, value in pairs(tensors) do classifier_tensors["bert." .. key] = value end
        classifier_tensors["classifier.weight"] = tensor(classifier_fixture.weight.values,
            classifier_fixture.weight.shape)
        classifier_tensors["classifier.bias"] = tensor(classifier_fixture.bias.values,
            classifier_fixture.bias.shape)
        bert.load_hf_weights(classifier, classifier_tensors)
        local logits, classifier_pooled = classifier(ids, {
            attention_mask = mask, token_type_ids = types, position_ids = positions,
        })
        assert(logits:dtype() == "float64" and classifier_pooled:dtype() == "float64")
        check.tensor(logits, classifier_fixture.expected_logits.shape,
            classifier_fixture.expected_logits.values, 1e-10)
        check.tensor(classifier_pooled, fixture.expected.pooled.shape,
            fixture.expected.pooled.values, 1e-10)
        local plain_logits, plain_pooled = classifier(ids)
        local compiled_classifier = sm.jit(classifier)
        local compiled_logits, compiled_pooled = compiled_classifier(ids)
        assert((compiled_logits - plain_logits):abs():max():get() <= 1e-10
            and (compiled_pooled - plain_pooled):abs():max():get() <= 1e-10)
        local classifier_roundtrip = bert.new_for_sequence_classification(classifier_config, device)
        bert.load_hf_weights(classifier_roundtrip, bert.hf_tensors(classifier))
        local logits_roundtrip = classifier_roundtrip(ids, {
            attention_mask = mask, token_type_ids = types, position_ids = positions,
        })
        assert((logits_roundtrip - logits):abs():max():get() <= 1e-12)
        local classifier_directory = os.tmpname()
        os.remove(classifier_directory)
        assert(os.execute("mkdir -p '" .. classifier_directory .. "'"))
        bert.save_pretrained(classifier, classifier_directory, { overwrite = true })
        local classifier_loaded = bert.from_pretrained(classifier_directory, { device = device })
        assert(classifier_loaded.config.num_labels == 3)
        local loaded_logits = classifier_loaded(ids, {
            attention_mask = mask, token_type_ids = types, position_ids = positions,
        })
        assert((loaded_logits - logits):abs():max():get() <= 1e-12)
        classifier:zero_grad()
        logits:sum():backward()
        assert(classifier.classifier.weight.grad and classifier.classifier.weight.grad:dtype() == "float64"
            and classifier.classifier.bias.grad and classifier.classifier.bias.grad:isfinite():all():get())
        check.fails("missing HF BERT tensor: classifier.bias", function()
            local missing = {}
            for key, value in pairs(tensors) do missing["bert." .. key] = value end
            missing["classifier.weight"] = tensor(classifier_fixture.weight.values,
                classifier_fixture.weight.shape)
            bert.load_hf_weights(bert.new_for_sequence_classification(classifier_config, device), missing)
        end)
        check.fails("unexpected HF BERT tensor: extra", function()
            local extra = bert.hf_tensors(classifier)
            extra.extra = tensor({ 1 }, { 1 })
            bert.load_hf_weights(bert.new_for_sequence_classification(classifier_config, device), extra)
        end)
        check.fails("BERT num_labels must be a positive exact integer", function()
            local bad_config = bert.config_from_hf(fixture.config)
            bad_config.num_labels = 0
            bert.new_for_sequence_classification(bad_config, device)
        end)
        check.fails("BERT checkpoint architecture cannot combine", function()
            bert.from_pretrained(classifier_directory, { device = device, mlm = true,
                sequence_classification = true })
        end)
        assert(os.execute("rm -rf '" .. classifier_directory .. "'"))
    end

    -- BertForTokenClassification per-token logits and HF persistence.
    do
        local token_config = bert.config_from_hf(fixture.config)
        token_config.num_labels = token_fixture.num_labels
        local token_model = bert.new_for_token_classification(token_config, device)
        local token_tensors = {}
        for key, value in pairs(tensors) do token_tensors["bert." .. key] = value end
        token_tensors["classifier.weight"] = tensor(token_fixture.weight.values, token_fixture.weight.shape)
        token_tensors["classifier.bias"] = tensor(token_fixture.bias.values, token_fixture.bias.shape)
        bert.load_hf_weights(token_model, token_tensors)
        local token_logits, token_sequence = token_model(ids, {
            attention_mask = mask, token_type_ids = types, position_ids = positions,
        })
        assert(token_logits:dtype() == "float64" and token_sequence:dtype() == "float64")
        check.tensor(token_logits, token_fixture.expected_logits.shape,
            token_fixture.expected_logits.values, 1e-10)
        check.tensor(token_sequence, fixture.expected.sequence.shape,
            fixture.expected.sequence.values, 1e-10)
        local plain_token_logits, plain_token_sequence = token_model(ids)
        local compiled_token = sm.jit(token_model)
        local compiled_token_logits, compiled_token_sequence = compiled_token(ids)
        assert((compiled_token_logits - plain_token_logits):abs():max():get() <= 1e-10
            and (compiled_token_sequence - plain_token_sequence):abs():max():get() <= 1e-10)
        local token_roundtrip = bert.new_for_token_classification(token_config, device)
        bert.load_hf_weights(token_roundtrip, bert.hf_tensors(token_model))
        local logits_roundtrip = token_roundtrip(ids, {
            attention_mask = mask, token_type_ids = types, position_ids = positions,
        })
        assert((logits_roundtrip - token_logits):abs():max():get() <= 1e-12)
        local token_directory = os.tmpname()
        os.remove(token_directory)
        assert(os.execute("mkdir -p '" .. token_directory .. "'"))
        bert.save_pretrained(token_model, token_directory, { overwrite = true })
        local token_loaded = bert.from_pretrained(token_directory, { device = device })
        assert(token_loaded.config.num_labels == 3)
        local loaded_logits = token_loaded(ids, {
            attention_mask = mask, token_type_ids = types, position_ids = positions,
        })
        assert((loaded_logits - token_logits):abs():max():get() <= 1e-12)
        token_model:zero_grad()
        token_logits:sum():backward()
        assert(token_model.classifier.weight.grad and token_model.classifier.weight.grad:dtype() == "float64"
            and token_model.classifier.bias.grad and token_model.classifier.bias.grad:isfinite():all():get())
        check.fails("missing HF BERT tensor: classifier.bias", function()
            local missing = {}
            for key, value in pairs(tensors) do missing["bert." .. key] = value end
            missing["classifier.weight"] = tensor(token_fixture.weight.values, token_fixture.weight.shape)
            bert.load_hf_weights(bert.new_for_token_classification(token_config, device), missing)
        end)
        check.fails("BERT checkpoint architecture cannot combine", function()
            bert.from_pretrained(token_directory, { device = device, token_classification = true,
                sequence_classification = true })
        end)
        assert(os.execute("rm -rf '" .. token_directory .. "'"))
    end

    -- BertForQuestionAnswering start/end logits and HF persistence.
    do
        local qa_config = bert.config_from_hf(fixture.config)
        local qa_model = bert.new_for_question_answering(qa_config, device)
        local qa_tensors = {}
        for key, value in pairs(tensors) do qa_tensors["bert." .. key] = value end
        qa_tensors["qa_outputs.weight"] = tensor(qa_fixture.weight.values, qa_fixture.weight.shape)
        qa_tensors["qa_outputs.bias"] = tensor(qa_fixture.bias.values, qa_fixture.bias.shape)
        bert.load_hf_weights(qa_model, qa_tensors)
        local start_logits, end_logits = qa_model(ids, {
            attention_mask = mask, token_type_ids = types, position_ids = positions,
        })
        assert(start_logits:dtype() == "float64" and end_logits:dtype() == "float64")
        check.tensor(start_logits, qa_fixture.expected_start.shape,
            qa_fixture.expected_start.values, 1e-10)
        check.tensor(end_logits, qa_fixture.expected_end.shape,
            qa_fixture.expected_end.values, 1e-10)
        local plain_start, plain_end = qa_model(ids)
        local compiled_qa = sm.jit(qa_model)
        local compiled_start, compiled_end = compiled_qa(ids)
        assert((compiled_start - plain_start):abs():max():get() <= 1e-10
            and (compiled_end - plain_end):abs():max():get() <= 1e-10)
        local qa_roundtrip = bert.new_for_question_answering(qa_config, device)
        bert.load_hf_weights(qa_roundtrip, bert.hf_tensors(qa_model))
        local start_roundtrip, end_roundtrip = qa_roundtrip(ids, {
            attention_mask = mask, token_type_ids = types, position_ids = positions,
        })
        assert((start_roundtrip - start_logits):abs():max():get() <= 1e-12)
        assert((end_roundtrip - end_logits):abs():max():get() <= 1e-12)
        local qa_directory = os.tmpname()
        os.remove(qa_directory)
        assert(os.execute("mkdir -p '" .. qa_directory .. "'"))
        qa_model.config.architectures = { "BertModel" }
        bert.save_pretrained(qa_model, qa_directory, { overwrite = true })
        local qa_loaded = bert.from_pretrained(qa_directory, { device = device })
        local loaded_start, loaded_end = qa_loaded(ids, {
            attention_mask = mask, token_type_ids = types, position_ids = positions,
        })
        assert((loaded_start - start_logits):abs():max():get() <= 1e-12)
        assert((loaded_end - end_logits):abs():max():get() <= 1e-12)
        qa_model:zero_grad()
        local qa_loss = start_logits:sum() + end_logits:sum()
        qa_loss:backward()
        assert(qa_model.qa_outputs.weight.grad and qa_model.qa_outputs.weight.grad:dtype() == "float64"
            and qa_model.qa_outputs.bias.grad and qa_model.qa_outputs.bias.grad:isfinite():all():get())
        check.fails("missing HF BERT tensor: qa_outputs.bias", function()
            local missing = {}
            for key, value in pairs(tensors) do missing["bert." .. key] = value end
            missing["qa_outputs.weight"] = tensor(qa_fixture.weight.values, qa_fixture.weight.shape)
            bert.load_hf_weights(bert.new_for_question_answering(qa_config, device), missing)
        end)
        check.fails("BERT checkpoint architecture cannot combine", function()
            bert.from_pretrained(qa_directory, { device = device, question_answering = true,
                token_classification = true })
        end)
        assert(os.execute("rm -rf '" .. qa_directory .. "'"))
    end

    -- State mapping and option validation.    -- State mapping and option validation.
    check.fails("expected a bert HuggingFace config", function()
        bert.config_from_hf({ model_type = "gpt2" })
    end)
    check.fails("missing HF BERT tensor", function()
        local missing = {}
        for key, value in pairs(tensors) do
            if key ~= "pooler.dense.bias" then missing[key] = value end
        end
        bert.load_hf_weights(bert.new(config, device), missing)
    end)
    check.fails("unexpected HF BERT tensor", function()
        local extra = {}
        for key, value in pairs(tensors) do extra[key] = value end
        extra.extra = tensor({ 1 }, { 1 })
        bert.load_hf_weights(bert.new(config, device), extra)
    end)
    check.fails("unknown BERT forward option", function()
        model(ids, { extra = true })
    end)
    check.fails("BERT attention_mask", function()
        model(ids, { attention_mask = tensor({ 1 }, { 1 }) })
    end)
    print("PASS " .. device .. " BERT encoder/pooler/classifier/token/QA NumPy parity, masks, HF mapping, persistence, float64 JIT, and gradients")
end
