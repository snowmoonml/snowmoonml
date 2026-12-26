-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    local function tensor(values, shape, dtype)
        return sm.tensor(values, shape, { device = device, dtype = dtype or "float64" })
    end
    local function close64(actual, shape, expected, tolerance)
        assert(actual:dtype() == "float64", "expected float64 output")
        check.tensor(actual:to("cpu"), shape, expected, tolerance or 1e-10)
    end
    local function parity64(name, layer64, input64, seed, tolerance)
        local layer32 = layer64._make32 and layer64._make32(seed) or nil
        local result
        if layer64._forward then
            result = layer64._forward(input64)
        else
            result = layer64(input64)
        end
        assert(result:dtype() == "float64", name .. " output dtype")
        local ref64 = result:detach()
        local reference = layer64._reference
        if reference then
            local expected = reference(input64:detach())
            assert(expected:dtype() == "float64")
            if expected:numel() > 0 then
                assert((result - expected):abs():max():get() <= (tolerance or 1e-10), name .. " parity")
            end
        end
        result:sum():backward()
        if layer64._parameters then
            for _, parameter in ipairs(layer64._parameters) do
                assert(parameter.grad and parameter.grad:dtype() == "float64", name .. " parameter gradient dtype")
            end
        end
        assert(input64.grad and input64.grad:dtype() == "float64", name .. " input gradient dtype")
        return ref64
    end

    -- Linear and Bilinear.
    do
        local layer = sm.nn.Linear(2, 2, { device = device, dtype = "float64", seed = 1730 })
        assert(layer.weight:dtype() == "float64" and layer.bias:dtype() == "float64")
        sm.no_grad(function()
            layer.weight:set_(1, 1, 1):set_(2, 1, 2):set_(-1, 2, 1):set_(3, 2, 2)
            layer.bias:set_(1, 1):set_(-2, 2)
        end)
        local input = tensor({ 1, 2, 3, 4 }, { 2, 2 }):requires_grad_()
        local output = layer(input)
        close64(output, { 2, 2 }, { 6, 3, 12, 7 })
        output:sum():backward()
        check.tensor(layer.weight.grad:to("cpu"), { 2, 2 }, { 4, 6, 4, 6 })
        check.tensor(layer.bias.grad:to("cpu"), { 2 }, { 2, 2 })
        check.tensor(input.grad:to("cpu"), { 2, 2 }, { 0, 5, 0, 5 })
        local compiled = sm.jit(layer)(input:detach())
        assert(compiled:dtype() == "float64" and (compiled - output):abs():max():get() <= 1e-12)
        local mapped = sm.vmap(function(sample) return layer(sample) end)(input:detach())
        assert(mapped:dtype() == "float64" and (mapped - output):abs():max():get() <= 1e-12)

        local bilinear = sm.nn.Bilinear(2, 2, 3, { device = device, dtype = "float64", seed = 17 })
        sm.no_grad(function()
            bilinear.weight:copy_(sm.ones({ 3, 2, 2 }, { device = device, dtype = "float64" }))
            bilinear.bias:copy_(tensor({ 1, 2, 3 }, { 3 }))
        end)
        local x1 = tensor({ 1, 2, 3, 4 }, { 2, 2 }):requires_grad_()
        local x2 = tensor({ 5, 6, 7, 8 }, { 2, 2 }):requires_grad_()
        local bilinear_out = bilinear(x1, x2)
        close64(bilinear_out, { 2, 3 }, { 34, 35, 36, 106, 107, 108 })
        bilinear_out:sum():backward()
        assert(x1.grad:dtype() == "float64" and x2.grad:dtype() == "float64"
            and bilinear.weight.grad:dtype() == "float64" and bilinear.bias.grad:dtype() == "float64")
    end

    -- Embedding and EmbeddingBag.
    do
        local layer = sm.nn.Embedding(3, 2, { device = device, dtype = "float64", seed = 1729, padding_index = 0 })
        assert(layer.weight:dtype() == "float64")
        sm.no_grad(function()
            layer.weight:copy_(tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 }))
        end)
        local ids = sm.indices({ 0, 2, 1 }, { 3 }, { device = device })
        local output = layer(ids)
        close64(output, { 3, 2 }, { 0, 0, 3, 4, 1, 2 })
        output:sum():backward()
        check.tensor(layer.weight.grad:to("cpu"), { 3, 2 }, { 1, 1, 1, 1, 0, 0 })
        sm.no_grad(function() layer.weight:zero_grad() end)
        local compiled = sm.jit(layer)
        local jitted = compiled(ids)
        assert(jitted:dtype() == "float64" and (jitted - output):abs():max():get() <= 1e-12)
        local nonpad_ids = sm.indices({ 1, 2, 1 }, { 3 }, { device = device })
        local functional_out = sm.nn.embedding(nonpad_ids, layer.weight)
        close64(functional_out, { 3, 2 }, { 1, 2, 3, 4, 1, 2 })
        local fvalue, ftangent = sm.jvp(function(w)
            return sm.nn.embedding(nonpad_ids, w)
        end, { layer.weight:detach() }, { tensor({ 1, 0, 0, 1, 1, 1 }, { 3, 2 }) })
        assert(fvalue:dtype() == "float64" and ftangent:dtype() == "float64")

        local bag = sm.nn.EmbeddingBag(3, 2, { device = device, dtype = "float64", seed = 7, mode = "mean", padding_index = 0 })
        sm.no_grad(function()
            bag.weight:copy_(tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 }))
        end)
        local bag_ids = sm.indices({ 1, 0, 3, 2 }, { 4 }, { device = device })
        local offsets = sm.indices({ 0, 2, 4 }, { 3 }, { device = device })
        local bag_out = bag(bag_ids, offsets)
        close64(bag_out, { 2, 2 }, { 1, 2, 4, 5 })
        bag_out:sum():backward()
        check.tensor(bag.weight.grad:to("cpu"), { 3, 2 }, { 1, 1, 0.5, 0.5, 0.5, 0.5 })
        local samples = tensor({ 2, -1, 3, 4 }, { 4 }):requires_grad_()
        local weighted = sm.nn.embedding_bag(bag.weight:detach(), bag_ids, offsets,
            { mode = "sum", padding_index = 0, per_sample_weights = samples })
        close64(weighted, { 2, 2 }, { 2, 4, 27, 34 })
        weighted:sum():backward()
        check.tensor(samples.grad:to("cpu"), { 4 }, { 3, 0, 11, 7 })
        local value, tangent = sm.jvp(function(weight_arg)
            return sm.nn.embedding_bag(weight_arg, bag_ids, offsets, { mode = "mean", padding_index = 0 })
        end, { bag.weight:detach() }, { tensor({ 1, 0, 0, 1, 1, 1 }, { 3, 2 }) })
        assert(value:dtype() == "float64" and tangent:dtype() == "float64")
        close64(value, { 2, 2 }, { 1, 2, 4, 5 })
    end

    -- Convolution and transposed convolution modules with float64 parameters.
    do
        local function check_conv(name, layer, input, tolerance)
            assert(layer.weight:dtype() == "float64")
            if layer.bias then assert(layer.bias:dtype() == "float64") end
            local output = layer(input)
            assert(output:dtype() == "float64", name .. " output")
            output:sum():backward()
            assert(input.grad and input.grad:dtype() == "float64", name .. " input gradient")
            assert(layer.weight.grad and layer.weight.grad:dtype() == "float64", name .. " weight gradient")
            if layer.bias then assert(layer.bias.grad:dtype() == "float64", name .. " bias gradient") end
            local x32 = input:detach():cast("float32")
            local layer32 = layer._make32 and layer._make32() or nil
            if layer32 then
                local output32 = layer32(x32)
                assert(output32:dtype() == "float32")
                assert((output:detach():cast("float32") - output32):abs():max():get() <= (tolerance or 2e-5),
                    name .. " float32 parity")
            end
        end
        local x1 = tensor({ 1, 2, 3, 4, 5, 6 }, { 1, 3, 2 }):requires_grad_()
        local conv1 = sm.nn.Conv1d(2, 2, 2, { device = device, dtype = "float64", seed = 11 })
        check_conv("Conv1d", conv1, x1)
        local x2 = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2 }):requires_grad_()
        local conv2 = sm.nn.Conv2d(2, 2, 2, { device = device, dtype = "float64", seed = 12 })
        check_conv("Conv2d", conv2, x2)
        local x3 = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 }):requires_grad_()
        local conv3 = sm.nn.Conv3d(1, 2, 2, { device = device, dtype = "float64", seed = 13 })
        check_conv("Conv3d", conv3, x3)
        local t1 = sm.nn.ConvTranspose1d(2, 2, 2, { device = device, dtype = "float64", seed = 14 })
        assert(t1.weight:dtype() == "float64" and t1.bias:dtype() == "float64")
        local t1_input = tensor({ 1, 2, 3, 4, 5, 6 }, { 1, 3, 2 }):requires_grad_()
        local t1_out = t1(t1_input)
        assert(t1_out:dtype() == "float64")
        t1_out:sum():backward()
        assert(t1_input.grad:dtype() == "float64" and t1.weight.grad:dtype() == "float64")
        local t2 = sm.nn.ConvTranspose2d(2, 2, 2, { device = device, dtype = "float64", seed = 15 })
        local t2_input = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2 }):requires_grad_()
        local t2_out = t2(t2_input)
        assert(t2_out:dtype() == "float64")
        t2_out:sum():backward()
        assert(t2_input.grad:dtype() == "float64" and t2.weight.grad:dtype() == "float64")
        local t3 = sm.nn.ConvTranspose3d(1, 2, 2, { device = device, dtype = "float64", seed = 16 })
        local t3_input = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 }):requires_grad_()
        local t3_out = t3(t3_input)
        assert(t3_out:dtype() == "float64")
        t3_out:sum():backward()
        assert(t3_input.grad:dtype() == "float64" and t3.weight.grad:dtype() == "float64")
        local grouped = sm.nn.Conv2d(2, 2, 2, { device = device, dtype = "float64", groups = 2, seed = 18 })
        local grouped_input = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2 }):requires_grad_()
        local grouped_out = grouped(grouped_input)
        assert(grouped_out:dtype() == "float64")
        grouped_out:sum():backward()
        assert(grouped_input.grad:dtype() == "float64" and grouped.weight.grad:dtype() == "float64")
    end

    -- Spatial unfold/fold and pooling operations.
    do
        local image = tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 },
            { 1, 4, 4, 1 }):requires_grad_()
        local patches = sm.nn.unfold2d(image, { 2, 2 }, { stride = { 2, 2 } })
        assert(patches:dtype() == "float64")
        close64(patches, { 1, 2, 2, 2, 2, 1 }, {
            1, 2, 5, 6, 3, 4, 7, 8,
            9, 10, 13, 14, 11, 12, 15, 16,
        })
        local rebuilt = sm.nn.fold2d(patches, { 4, 4 }, { 2, 2 }, { stride = { 2, 2 } })
        assert(rebuilt:dtype() == "float64")
        check.tensor(rebuilt:to("cpu"), { 1, 4, 4, 1 }, {
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
        }, 1e-10)
        local signal = tensor({ 1, 2, 3, 4, 5, 6 }, { 1, 3, 2 }):requires_grad_()
        local p1 = sm.nn.unfold1d(signal, 2)
        assert(p1:dtype() == "float64" and sm.nn.fold1d(p1, 3, 2):dtype() == "float64")
        local volume = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 }):requires_grad_()
        local p3 = sm.nn.unfold3d(volume, 2)
        assert(p3:dtype() == "float64")
        local f3 = sm.nn.fold3d(p3, { 2, 2, 2 }, 2)
        assert(f3:dtype() == "float64")
        check.tensor(f3:to("cpu"), { 1, 2, 2, 2, 1 }, { 1, 2, 3, 4, 5, 6, 7, 8 }, 1e-10)
        local cloned = image:detach():clone():requires_grad_()
        local max_pool = sm.nn.max_pool2d(cloned, 2)
        close64(max_pool, { 1, 2, 2, 1 }, { 6, 8, 14, 16 })
        max_pool:sum():backward()
        assert(cloned.grad:dtype() == "float64")
        local avg_input = image:detach():clone():requires_grad_()
        local avg_pool = sm.nn.avg_pool2d(avg_input, 2)
        close64(avg_pool, { 1, 2, 2, 1 }, { 3.5, 5.5, 11.5, 13.5 })
        avg_pool:sum():backward()
        assert(avg_input.grad:dtype() == "float64")
        local adaptive = sm.nn.adaptive_avg_pool2d(image:detach(), { 2, 2 })
        assert(adaptive:dtype() == "float64")
        local adaptive_input = image:detach():clone():requires_grad_()
        local adaptive_max = sm.nn.adaptive_max_pool2d(adaptive_input, 2)
        assert(adaptive_max:dtype() == "float64")
        adaptive_max:sum():backward()
        assert(adaptive_input.grad:dtype() == "float64")
        local lp_input = image:detach():clone():requires_grad_()
        local lp = sm.nn.lp_pool2d(lp_input, 2, 2)
        close64(lp, { 1, 2, 2, 1 }, { math.sqrt(1 + 4 + 25 + 36), math.sqrt(9 + 16 + 49 + 64),
            math.sqrt(81 + 100 + 169 + 196), math.sqrt(121 + 144 + 225 + 256) })
        lp:sum():backward()
        assert(lp_input.grad:dtype() == "float64")
        local pooled1 = sm.nn.max_pool3d(volume:detach(), 2)
        assert(pooled1:dtype() == "float64")
        local point = image:detach()
        local direction = sm.ones(point:shape(), { device = device, dtype = "float64" })
        local avg_layer = sm.nn.AvgPool2d(2, { stride = 1 })
        local function objective(x)
            local y = avg_layer(x)
            return (y * y * y):sum()
        end
        local first = sm.grad(objective)
        local reverse = sm.grad(function(x) return (first(x) * direction):sum() end)(point)
        local _, mixed = sm.jvp(first, { point }, { direction })
        assert(mixed:dtype() == "float64" and reverse:dtype() == "float64")
        assert((mixed - reverse):abs():max():get() <= 1e-9)
    end

    -- Recurrent modules and cells.
    do
        local sequence = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 4, 2 })
        for _, kind in ipairs({ "RNN", "GRU", "LSTM" }) do
            local layer = sm.nn[kind](2, 3, { device = device, dtype = "float64", seed = 31 })
            assert(layer.weight_ih:dtype() == "float64" and layer.weight_hh:dtype() == "float64")
            local input = sequence:clone():requires_grad_()
            local output, hidden, cell = layer(input)
            assert(output:dtype() == "float64" and hidden:dtype() == "float64")
            if cell then assert(cell:dtype() == "float64") end
            local reference32 = sm.nn[kind](2, 3, { device = device, dtype = "float32", seed = 31 })
            local expected32 = reference32(sequence:cast("float32"))
            assert((output:detach():cast("float32") - expected32):abs():max():get() <= 2e-5,
                kind .. " float32 parity")
            output:sum():backward()
            assert(input.grad:dtype() == "float64" and layer.weight_ih.grad:dtype() == "float64")
            local cell_layer = sm.nn[kind .. "Cell"](2, 3, { device = device, dtype = "float64", seed = 32 })
            local cell_input = tensor({ 1, 2, 3, 4 }, { 2, 2 }):requires_grad_()
            local cell_output = cell_layer(cell_input)
            assert(cell_output:dtype() == "float64")
            cell_output:sum():backward()
            assert(cell_input.grad:dtype() == "float64" and cell_layer.weight_ih.grad:dtype() == "float64")
            local stacked = sm.nn[kind](2, 3, { device = device, dtype = "float64", seed = 33,
                num_layers = 2, bidirectional = true, dropout = 0 })
            local stacked_out, stacked_hidden, stacked_cell = stacked(sequence:detach())
            assert(stacked_out:dtype() == "float64" and stacked_hidden:dtype() == "float64")
            if stacked_cell then assert(stacked_cell:dtype() == "float64") end
        end
    end

    -- Dropout and channel-wise dropout variants.
    do
        local input = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 2, 2 }):requires_grad_()
        local module = sm.nn.Dropout(0.5, { seed = 41 }):train()
        local output = module(input)
        assert(output:dtype() == "float64" and output:shape()[1] == 2)
        output:sum():backward()
        assert(input.grad:dtype() == "float64")
        assert((module:eval()(input:detach()) - input):abs():max():get() == 0)
        local value, tangent = sm.jvp(function(x)
            return sm.nn.dropout(x, 0.25, 123)
        end, { input:detach() }, { sm.ones(input:shape(), { device = device, dtype = "float64" }) })
        assert(value:dtype() == "float64" and tangent:dtype() == "float64")
        local image = tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 },
            { 1, 2, 2, 4 }):requires_grad_()
        local image_module = sm.nn.Dropout2d(0.5, { seed = 42 }):train()
        local dropped = image_module(image)
        assert(dropped:dtype() == "float64")
        dropped:sum():backward()
        assert(image.grad:dtype() == "float64")
        assert((image_module:eval()(image:detach()) - image):abs():max():get() == 0)
        local alpha = sm.nn.AlphaDropout(0.5, { seed = 43 }):train()(input:detach())
        assert(alpha:dtype() == "float64")
    end

    -- LogSumExp, cross entropy, NLL, regression, distribution, and margin losses.
    do
        local logits = tensor({ 0, 0, 0, 0 }, { 2, 2 }):requires_grad_()
        local labels = sm.indices({ 1, 2 }, { 2 }, { device = device })
        local ce = sm.nn.cross_entropy(logits, labels)
        close64(ce, {}, { math.log(2) })
        ce:backward()
        check.tensor(logits.grad:to("cpu"), { 2, 2 }, { -0.25, 0.25, 0.25, -0.25 })
        assert(sm.logsumexp(logits:detach(), 2):dtype() == "float64")
        close64(sm.logsumexp(logits:detach(), 2), { 2 }, { math.log(2), math.log(2) })
        local log_probs = tensor({ -math.log(2), -math.log(2), -math.log(2), -math.log(2) },
            { 2, 2 }):requires_grad_()
        local nll = sm.nn.nll_loss(log_probs, labels)
        close64(nll, {}, { math.log(2) })
        nll:backward()
        assert(log_probs.grad:dtype() == "float64")
        local probabilities = tensor({ 0.5, 0.5, 0.5, 0.5 }, { 2, 2 })
        local dense = sm.nn.cross_entropy(logits:detach(), probabilities, { validate_targets = true })
        close64(dense, {}, { math.log(2) })
        local function ce_objective(value) return sm.nn.cross_entropy(value, labels) end
        local first = sm.grad(ce_objective)(logits:detach())
        local second = sm.grad(function(value) return (first * value):sum() end)(logits:detach())
        assert(first:dtype() == "float64" and second:dtype() == "float64")
        local _, tangent = sm.jvp(ce_objective, { logits:detach() }, {
            sm.ones(logits:shape(), { device = device, dtype = "float64" }),
        })
        assert(tangent:dtype() == "float64")

        local predictions = tensor({ 1, 2, 3, 4 }, { 2, 2 }):requires_grad_()
        local targets = tensor({ 2, 1, 4, 3 }, { 2, 2 })
        local expected = {
            { "mse_loss", sm.nn.mse_loss(predictions, targets) },
            { "l1_loss", sm.nn.l1_loss(predictions, targets) },
            { "huber_loss", sm.nn.huber_loss(predictions, targets) },
            { "smooth_l1_loss", sm.nn.smooth_l1_loss(predictions, targets) },
            { "kl_div", sm.nn.kl_div(sm.log_softmax(predictions, 2), sm.softmax(targets, 2)) },
            { "binary_cross_entropy", sm.nn.binary_cross_entropy(sm.softmax(predictions, 2),
                sm.softmax(targets, 2)) },
            { "bce_logits", sm.nn.binary_cross_entropy_with_logits(predictions, targets) },
            { "soft_margin", sm.nn.soft_margin_loss(predictions, targets) },
            { "hinge", sm.nn.hinge_loss(predictions, targets) },
            { "multilabel", sm.nn.multilabel_soft_margin_loss(predictions, targets) },
        }
        for _, entry in ipairs(expected) do
            assert(entry[2]:dtype() == "float64", entry[1] .. " dtype")
        end
        local signs = sm.where(tensor({ 1, 0, 1, 0 }, { 2, 2 }):gt(0), 1.0, -1.0)
        local anchor = tensor({ 1, 2, 3, 4 }, { 2, 2 })
        local positive = tensor({ 2, 3, 4, 5 }, { 2, 2 })
        local negative = tensor({ 0, 1, 2, 3 }, { 2, 2 })
        assert(sm.nn.triplet_margin_loss(anchor, positive, negative):dtype() == "float64")
        assert(sm.nn.triplet_margin_with_distance_loss(anchor, positive, negative):dtype() == "float64")
        assert(sm.nn.multi_margin_loss(predictions, labels):dtype() == "float64")
        assert(sm.nn.margin_ranking_loss(predictions, targets, signs):dtype() == "float64")
        assert(sm.nn.hinge_embedding_loss(predictions, signs):dtype() == "float64")
        assert(sm.nn.poisson_nll_loss(predictions:abs(), targets:abs()):dtype() == "float64")
        local variance = sm.ones({ 2, 2 }, { device = device, dtype = "float64" })
        assert(sm.nn.gaussian_nll_loss(predictions, targets, variance):dtype() == "float64")
        assert(sm.nn.cosine_embedding_loss(anchor, positive, tensor({ 1, -1 }, { 2 })):dtype() == "float64")
    end

    -- RoPE tables/apply, KV cache, Attention, and Transformer stack.
    do
        local head = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 1, 2, 4 },
            { device = device, dtype = "float64" }):requires_grad_()
        local tables64 = sm.nn.rope_tables(2, { dims = 4, base = 10000, device = device, dtype = "float64" })
        assert(tables64:dtype() == "float64")
        local rotated = sm.nn.rope(head, { tables = tables64 })
        assert(rotated:dtype() == "float64")
        rotated:sum():backward()
        assert(head.grad:dtype() == "float64")
        local value, tangent = sm.jvp(function(x)
            return sm.nn.rope(x, { tables = tables64, layout = "interleaved" })
        end, { head:detach() }, { sm.ones(head:shape(), { device = device, dtype = "float64" }) })
        assert(value:dtype() == "float64" and tangent:dtype() == "float64")
        local direct = sm.nn.rope(head:detach(), { dims = 4, base = 10000, position_offset = 1 })
        assert(direct:dtype() == "float64")
        local compiled_rope = sm.jit(function(x, p)
            return sm.nn.rope(x, { positions = p, dims = 4, base = 10000 })
        end)
        local positions = sm.indices({ 0, 1 }, { 2 }, { device = device })
        assert(compiled_rope(head:detach(), positions):dtype() == "float64")

        local attention = sm.nn.Attention(4, { heads = 2, context = 4, device = device,
            dtype = "float64", seed = 51 })
        assert(attention.qkv.weight:dtype() == "float64" and attention.project.weight:dtype() == "float64")
        local sequence = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 4 },
            { device = device, dtype = "float64" }):requires_grad_()
        local attended = attention(sequence)
        assert(attended:dtype() == "float64")
        attended:sum():backward()
        assert(sequence.grad:dtype() == "float64")
        for _, parameter in ipairs(attention:parameters()) do
            assert(parameter.grad and parameter.grad:dtype() == "float64")
        end
        local mask = sm.tensor({ 0, 1, 0, 0 }, { 1, 2, 2 }, { device = device, dtype = "float64" })
        local masked = attention(sequence:detach(), { attention_mask = mask })
        assert(masked:dtype() == "float64" and masked:isfinite():all():get())
        local cache = sm.nn.KVCache({ batch = 1, heads = 2, capacity = 4, key_depth = 2,
            value_depth = 2, device = device, dtype = "float64" })
        local cached_attention = sm.nn.Attention(4, { heads = 2, context = 4, device = device,
            dtype = "float64", seed = 52 })
        local full = sm.no_grad(function() return cached_attention(sequence:detach()) end)
        local prefix, suffix
        sm.no_grad(function()
            prefix = cached_attention(sequence:detach():slice(2, 1, 1), { cache = cache })
            suffix = cached_attention(sequence:detach():slice(2, 2, 2), { cache = cache })
        end)
        assert(prefix:dtype() == "float64" and suffix:dtype() == "float64")
        assert((sm.concat({ prefix, suffix }, 2) - full):abs():max():get() <= 1e-10)

        for _, kind in ipairs({ "TransformerEncoderLayer", "TransformerDecoderLayer" }) do
            local layer = sm.nn[kind](4, 2, { device = device, dtype = "float64", seed = 53, dropout = 0 })
            local input = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 4 }):requires_grad_()
            local output = kind == "TransformerEncoderLayer" and layer(input)
                or layer(input, input:detach())
            assert(output:dtype() == "float64")
            output:sum():backward()
            assert(input.grad:dtype() == "float64")
            local bool_mask = sm.tensor({ false, false, false, true }, { 1, 2, 2 }, { device = device, dtype = "bool" })
            local masked_output = kind == "TransformerEncoderLayer" and layer(input:detach(), { mask = bool_mask })
                or layer(input:detach(), input:detach(), { self_mask = bool_mask })
            assert(masked_output:dtype() == "float64" and masked_output:isfinite():all():get())
        end
        local transformer = sm.nn.Transformer(4, 2, { device = device, dtype = "float64", seed = 54,
            num_encoder_layers = 1, num_decoder_layers = 1, dim_feedforward = 8, dropout = 0 })
        local source = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 4 }):requires_grad_()
        local target = tensor({ 8, 7, 6, 5, 4, 3, 2, 1 }, { 1, 2, 4 }):requires_grad_()
        local output = transformer(source, target)
        assert(output:dtype() == "float64")
        output:sum():backward()
        assert(source.grad:dtype() == "float64" and target.grad:dtype() == "float64")
        for _, parameter in ipairs(transformer:parameters()) do
            assert(parameter:dtype() == "float64")
        end
    end

    -- LoRA and initializers.
    do
        for _, family in ipairs({ "xavier_uniform", "xavier_normal", "kaiming_uniform",
            "kaiming_normal", "orthogonal" }) do
            local created = sm.nn.init[family]({ 2, 2 }, { device = device, dtype = "float64", seed = 61 })
            assert(created:dtype() == "float64" and created:isfinite():all():get(), family)
        end
        local inplace = tensor({ 1, 2, 3, 4 }, { 2, 2 })
        sm.nn.init.uniform_(inplace, { low = -1, high = 1, seed = 62 })
        sm.nn.init.normal_(inplace, { mean = 0, std = 1, seed = 63 })
        sm.nn.init.trunc_normal_(inplace, { mean = 0, std = 1, a = -2, b = 2, seed = 64 })
        assert(inplace:dtype() == "float64" and inplace:isfinite():all():get())
        local linear = sm.nn.Linear(2, 2, { device = device, dtype = "float64", seed = 65 })
        sm.nn.lora.attach(linear, { rank = 1, alpha = 2, seed = 66, dtype = "float64" })
        assert(linear.lora.a:dtype() == "float64" and linear.lora.b:dtype() == "float64")
        local input = tensor({ 1, 2, 3, 4 }, { 2, 2 }):requires_grad_()
        local output = linear(input)
        assert(output:dtype() == "float64")
        output:sum():backward()
        assert(input.grad:dtype() == "float64" and linear.lora.a.grad:dtype() == "float64"
            and linear.lora.b.grad:dtype() == "float64")
        local before = linear(input:detach())
        sm.nn.lora.merge(linear)
        assert((linear(input:detach()) - before):abs():max():get() <= 1e-10)
        sm.nn.lora.unmerge(linear)
        assert((linear(input:detach()) - before):abs():max():get() <= 1e-10)
    end

    -- Float64 CTC loss/decode and example decoder models.
    do
        local logits = tensor({ 0, 0, 0, 0, 0, 0 }, { 1, 2, 3 }):requires_grad_()
        local loss = sm.nn.ctc_loss(logits, { { 2 } })
        assert(loss:dtype() == "float64")
        close64(loss, {}, { math.log(3) })
        loss:backward()
        check.tensor(logits.grad:to("cpu"), { 1, 2, 3 }, { 0, -1 / 3, 1 / 3, 0, -1 / 3, 1 / 3 }, 1e-10)
        local sequences = sm.nn.ctc_decode(sm.tensor({ 0, 1, 0, 2 },
            { 1, 2, 2 }, { device = device, dtype = "float64" }))
        assert(sequences[1][1] == 2)
        local value, tangent = sm.jvp(function(x) return sm.nn.ctc_loss(x, { { 2 } }) end,
            { logits:detach() }, { sm.ones(logits:shape(), { device = device, dtype = "float64" }) })
        assert(value:dtype() == "float64" and tangent:dtype() == "float64")

        local llama = require("examples.llama.llama_model")
        local llama_config = llama.config_from_hf({
            model_type = "llama", vocab_size = 7, hidden_size = 4, num_attention_heads = 2,
            num_key_value_heads = 1, head_dim = 2, intermediate_size = 8, num_hidden_layers = 1,
            max_position_embeddings = 4, rms_norm_eps = 1e-5, rope_theta = 10000,
            tie_word_embeddings = false, dtype = "float64", seed = 71,
        })
        local llama_model = llama.new(llama_config, device)
        local model_ids = sm.indices({ 1, 2, 3 }, { 1, 3 }, { device = device })
        local llama_logits = sm.no_grad(function() return llama_model(model_ids) end)
        assert(llama_logits:dtype() == "float64" and llama_logits:isfinite():all():get())
        local llama_cache = sm.nn.KVCache({ batch = 1, heads = 1, key_depth = 2,
            value_depth = 2, capacity = 4, device = device, dtype = "float64" })
        local cached = sm.no_grad(function() return llama_model(model_ids, { caches = { llama_cache } }) end)
        assert(cached:dtype() == "float64" and cached:isfinite():all():get())

        local gpt2 = require("examples.gpt2.gpt2_model")
        local gpt2_model = gpt2.new({
            vocab_size = 7, hidden_size = 4, num_heads = 2, num_layers = 1,
            max_positions = 4, context = 4, dtype = "float64", seed = 72,
        }, device)
        local gpt2_logits = sm.no_grad(function() return gpt2_model(model_ids) end)
        assert(gpt2_logits:dtype() == "float64" and gpt2_logits:isfinite():all():get())

        local gpt_neo = require("examples.tinystories.gpt_neo")
        local neo_model = gpt_neo.new({
            vocab_size = 7, hidden_size = 4, num_heads = 2, num_layers = 1,
            max_positions = 4, window_size = 4, context = 4, dtype = "float64", seed = 73,
        }, device)
        local neo_logits = sm.no_grad(function() return neo_model(model_ids) end)
        assert(neo_logits:dtype() == "float64" and neo_logits:isfinite():all():get())
    end

    print("PASS " .. device .. " float64 Linear/Bilinear/Embedding/EmbeddingBag/Conv/Transpose/Unfold/Fold/Pool/Recurrent")
end
