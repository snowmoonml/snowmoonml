-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local vit = require("examples.vit.vit_model")
local check = require("tests.check")
local fixture = require("tests.fixtures.vit_reference")

return function(device)
    local function tensor(entry)
        return sm.tensor(entry.values, entry.shape, { device = device, dtype = "float64" })
    end
    local tolerance = device == "cuda" and 1e-9 or 1e-10
    local config = vit.config_from_hf(fixture.config)
    assert(config.model_type == "vit" and config.hidden_size == 4 and config.num_hidden_layers == 1)
    assert(#config.image_size == 2 and config.image_size[1] == 4 and config.patch_size[2] == 2)
    local pixels = tensor(fixture.inputs.pixel_values)
    local base = vit.new(config, device)
    local base_tensors = {}
    for key, entry in pairs(fixture.base_tensors) do base_tensors[key] = tensor(entry) end
    vit.load_hf_weights(base, base_tensors)
    local sequence = sm.no_grad(function() return base(pixels) end)
    check.tensor(sequence, fixture.expected.sequence.shape, fixture.expected.sequence.values, tolerance)
    local pooled = sm.no_grad(function() return base.pooler(sequence) end)
    check.tensor(pooled, fixture.expected.pooled.shape, fixture.expected.pooled.values, tolerance)
    local compiled = sm.jit(base)
    check.tensor(compiled(pixels), fixture.expected.sequence.shape, fixture.expected.sequence.values, tolerance)
    local imported = sm.jit_import(sm.jit_export(compiled))
    check.tensor(sm.no_grad(function() return imported(pixels) end),
        fixture.expected.sequence.shape, fixture.expected.sequence.values, tolerance)

    local exported = vit.hf_tensors(base)
    assert(exported["embeddings.patch_embeddings.projection.weight"] ~= nil
        and exported["embeddings.position_embeddings"] ~= nil and exported["pooler.dense.weight"] ~= nil)
    local fresh = vit.new(vit.config_from_hf(fixture.config), device)
    vit.load_hf_weights(fresh, exported)
    check.tensor(sm.no_grad(function() return fresh(pixels) end),
        fixture.expected.sequence.shape, fixture.expected.sequence.values, tolerance)

    local classifier_config = vit.config_from_hf(fixture.config)
    local classifier = vit.new_for_image_classification(classifier_config, device)
    local classifier_tensors = {}
    for key, entry in pairs(fixture.classifier_tensors) do classifier_tensors[key] = tensor(entry) end
    vit.load_hf_weights(classifier, classifier_tensors)
    local logits = sm.no_grad(function() return classifier(pixels) end)
    check.tensor(logits, fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)
    local classifier_compiled = sm.jit(classifier)
    check.tensor(classifier_compiled(pixels), fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)
    local classifier_export = vit.hf_tensors(classifier)
    assert(classifier_export["vit.embeddings.cls_token"] ~= nil and classifier_export["classifier.weight"] ~= nil
        and classifier_export["vit.pooler.dense.weight"] == nil)
    local fresh_classifier = vit.new_for_image_classification(vit.config_from_hf(fixture.config), device)
    vit.load_hf_weights(fresh_classifier, classifier_export)
    check.tensor(sm.no_grad(function() return fresh_classifier(pixels) end),
        fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)

    local input_grad = pixels:detach():requires_grad_()
    local trainable = vit.new_for_image_classification(vit.config_from_hf(fixture.config), device)
    vit.load_hf_weights(trainable, classifier_export)
    local loss = trainable(input_grad):sum()
    loss:backward()
    assert(input_grad.grad and input_grad.grad:dtype() == "float64" and input_grad.grad:isfinite():all():get())
    assert(trainable.classifier.weight.grad and trainable.classifier.weight.grad:dtype() == "float64")

    for _, entry in ipairs({ { base, "ViTModel" }, { classifier, "ViTForImageClassification" } }) do
        local model, architecture = entry[1], entry[2]
        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        vit.save_pretrained(model, directory)
        local restored = vit.from_pretrained(directory, { device = device })
        local expected = architecture == "ViTModel" and fixture.expected.sequence.values
            or fixture.expected.logits.values
        for _, name in ipairs(restored.config.architectures) do assert(name == architecture) end
        check.tensor(sm.no_grad(function() return restored(pixels) end),
            architecture == "ViTModel" and { 1, 5, 4 } or { 1, 3 }, expected, tolerance)
        check.fails("unknown ViT from_pretrained option", function()
            vit.from_pretrained(directory, { extra = true })
        end)
        assert(os.execute("rm -rf '" .. directory .. "'"))
    end

    do
        local dropout_config = {}
        for key, value in pairs(fixture.config) do dropout_config[key] = value end
        dropout_config.hidden_dropout_prob = 0.25
        dropout_config.attention_probs_dropout_prob = 0.25
        local dropout_model = vit.new(vit.config_from_hf(dropout_config), device)
        vit.load_hf_weights(dropout_model, base_tensors)
        dropout_model:eval()
        check.tensor(sm.no_grad(function() return dropout_model(pixels) end),
            fixture.expected.sequence.shape, fixture.expected.sequence.values, tolerance)
        dropout_model:train(true)
        local trained = sm.no_grad(function() return dropout_model(pixels) end)
        assert(trained:isfinite():all():get())
        assert((trained - sequence):abs():max():get() > 1e-6)
    end

    do
        local quick = {}
        for key, value in pairs(fixture.config) do quick[key] = value end
        quick.hidden_act = "quick_gelu"
        local model = vit.new(vit.config_from_hf(quick), device)
        local output = model(pixels)
        assert(output:isfinite():all():get())
        check.tensor(sm.jit(model)(pixels), output:shape(), output:to_table({ flat = true }), 1e-10)
        check.fails("ViT hidden_act must be", function()
            local bad = {}
            for key, value in pairs(fixture.config) do bad[key] = value end
            bad.hidden_act = "mystery"
            vit.config_from_hf(bad)
        end)
    end

    check.fails("missing HF ViT tensor", function()
        local partial = {}
        for key, value in pairs(base_tensors) do
            if key ~= "layernorm.bias" then partial[key] = value end
        end
        vit.load_hf_weights(vit.new(config, device), partial)
    end)
    check.fails("unexpected HF ViT tensor", function()
        local extra = {}
        for key, value in pairs(base_tensors) do extra[key] = value end
        extra.extra = tensor({ shape = { 1 }, values = { 0 } })
        vit.load_hf_weights(vit.new(config, device), extra)
    end)
    check.fails("checkpoint shape mismatch", function()
        local bad = {}
        for key, value in pairs(base_tensors) do bad[key] = value end
        bad["layernorm.bias"] = tensor({ shape = { 2 }, values = { 1, 2 } })
        vit.load_hf_weights(vit.new(config, device), bad)
    end)
    check.fails("pixel_values must have shape", function()
        base(sm.ones({ 3, 4 }, { device = device, dtype = "float64" }))
    end)
    check.fails("pixel_values must have 3 channels", function()
        base(sm.ones({ 1, 2, 4, 4 }, { device = device, dtype = "float64" }))
    end)
    check.fails("height and width must match image_size", function()
        base(sm.ones({ 1, 3, 6, 6 }, { device = device, dtype = "float64" }))
    end)
    check.fails("hidden_size must be divisible", function()
        local bad = {}
        for key, value in pairs(fixture.config) do bad[key] = value end
        bad.num_attention_heads = 3
        vit.config_from_hf(bad)
    end)
    print("PASS " .. device .. " ViT base/classifier config, HF mapping, NumPy parity, pooled/logits, compiled forward, dropout, and persistence")
end
