-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local nn = sm.nn

local device = arg[1] or "cpu"
local options = { device = device }
local generator = sm.random.generator(2026)

local function finite(value)
    assert(value == value and math.abs(value) < math.huge, "training produced a non-finite value")
    return value
end

local function assert_finite(tensor, label)
    assert(tensor:isfinite():all():get(), label .. " contains a non-finite value")
end

local function train(model, loss_fn, steps, rate)
    local optimizer = sm.optim.AdamW(model:parameters(), { lr = rate, weight_decay = 0 })
    local initial
    local last
    for step = 1, steps do
        optimizer:zero_grad()
        local loss = loss_fn()
        last = finite(loss:get())
        if step == 1 then initial = last end
        loss:backward()
        for _, parameter in ipairs(model:parameters()) do
            if parameter.grad then assert_finite(parameter.grad, "parameter gradient") end
        end
        optimizer:step()
    end
    local final = sm.no_grad(function() return finite(loss_fn():get()) end)
    return initial, final, last
end

-- 1. Linear regression ------------------------------------------------------
do
    local inputs = sm.tensor({ -2, -1, 0, 1, 2 }, nil, options)
    local targets = sm.tensor({ -3, -1, 1, 3, 5 }, nil, options)
    local weight = sm.tensor({ 0 }, nil, { device = device, requires_grad = true })
    local bias = sm.tensor({ 0 }, nil, { device = device, requires_grad = true })
    local optimizer = sm.optim.AdamW({ weight, bias }, { lr = 0.1, weight_decay = 0 })
    for _ = 1, 100 do
        optimizer:zero_grad()
        local loss = ((inputs * weight + bias - targets) ^ 2):mean()
        loss:backward()
        optimizer:step()
    end
    assert(math.abs(weight:get(1) - 2) < 0.02 and math.abs(bias:get(1) - 1) < 0.02,
        "linear regression did not recover y = 2x + 1")
    print("PASS model linear regression")
end

-- 2. MLP classifier ---------------------------------------------------------
do
    local xs, labels = {}, {}
    local samples = 48
    for index = 1, samples do
        local angle = index * 0.37
        local radius = (index % 2 == 0) and 0.3 or 0.9
        xs[#xs + 1] = radius * math.cos(angle)
        xs[#xs + 1] = radius * math.sin(angle)
        labels[index] = (index % 2 == 0) and 1 or 2
    end
    local X = sm.tensor(xs, { samples, 2 }, options)
    local Y = sm.indices(labels, { samples }, { device = device })
    local model = nn.Sequential(
        nn.Linear(2, 16, { seed = 11, device = device }),
        nn.ReLU(),
        nn.Linear(16, 2, { seed = 12, device = device })
    )
    local initial, final = train(model, function() return nn.cross_entropy(model(X), Y) end, 220, 0.05)
    assert(final < 0.05 and final < initial * 0.2, "MLP classifier did not converge: " .. final)
    model:eval()
    local metric = sm.metrics.accuracy()
    sm.no_grad(function() metric:update(model(X), Y) end)
    assert(metric:compute() >= 0.95, "MLP classifier accuracy was too low")
    print(("PASS model MLP classifier (loss %.6f -> %.6f)"):format(initial, final))
end

-- 3. CNN classifier with BatchNorm -----------------------------------------
do
    local samples, height, width = 12, 8, 8
    local images, labels = {}, {}
    for index = 1, samples do
        local label = (index % 2 == 1) and 1 or 2
        for row = 0, height - 1 do
            for column = 0, width - 1 do
                local pattern = label == 1 and (row < 4) or (column < 4)
                local ripple = ((index + row * 3 + column * 5) % 7 - 3) * 0.02
                images[#images + 1] = (pattern and 1 or 0) + ripple
            end
        end
        labels[index] = label
    end
    local X = sm.tensor(images, { samples, height, width, 1 }, options)
    local Y = sm.indices(labels, { samples }, { device = device })
    local relu = nn.ReLU()
    local model = nn.Sequential(
        nn.Conv2d(1, 4, 3, { padding = 1, seed = 21, device = device }),
        nn.BatchNorm(4, { device = device }),
        relu,
        nn.MaxPool2d(2),
        nn.Conv2d(4, 4, 3, { padding = 1, seed = 22, device = device }),
        nn.BatchNorm(4, { device = device }),
        relu,
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(16, 2, { seed = 23, device = device })
    )
    model:train()
    local initial, final = train(model, function() return nn.cross_entropy(model(X), Y) end, 70, 0.05)
    assert(final < 0.05 and final < initial * 0.15, "CNN classifier did not converge: " .. final)
    model:eval()
    local evaluation = sm.no_grad(function() return nn.cross_entropy(model(X), Y):get() end)
    assert(finite(evaluation) < 0.05, "CNN evaluation loss regressed")
    print(("PASS model CNN + BatchNorm (loss %.6f -> %.6f)"):format(initial, final))
end

-- 4. Autoencoder ------------------------------------------------------------
do
    local samples, features = 16, 8
    local values = {}
    for sample = 1, samples do
        for feature = 1, features do
            values[#values + 1] = math.sin((sample * 2 + feature * 3) / 5)
        end
    end
    local X = sm.tensor(values, { samples, features }, options)
    local model = nn.Sequential(
        nn.Linear(features, 4, { seed = 31, device = device }),
        nn.Sigmoid(),
        nn.Linear(4, 2, { seed = 32, device = device }),
        nn.Sigmoid(),
        nn.Linear(2, 4, { seed = 33, device = device }),
        nn.Sigmoid(),
        nn.Linear(4, features, { seed = 34, device = device })
    )
    local initial, final = train(model, function() return nn.mse_loss(model(X), X) end, 120, 0.05)
    assert(final < initial * 0.25, "autoencoder failed to reduce reconstruction error")
    print(("PASS model autoencoder (MSE %.6f -> %.6f)"):format(initial, final))
end

-- 5. Variational autoencoder ------------------------------------------------
do
    local samples, features, latent = 8, 12, 3
    local values = {}
    for sample = 1, samples do
        for feature = 1, features do
            values[#values + 1] = math.cos((sample * 3 + feature * 5) / 7)
        end
    end
    local X = sm.tensor(values, { samples, features }, options)
    local model = nn.Module(function(self, input, noise)
        local hidden = self.encoder(input):relu()
        local mean = self.mean(hidden)
        local logvar = self.logvar(hidden)
        local std = (logvar * 0.5):exp()
        local sample = mean + std * noise
        local decoded = self.decoder1(sample):relu()
        return self.decoder2(decoded), mean, logvar
    end)
    model:register_module("encoder", nn.Linear(features, 8, { seed = 41, device = device }))
    model:register_module("mean", nn.Linear(8, latent, { seed = 42, device = device }))
    model:register_module("logvar", nn.Linear(8, latent, { seed = 43, device = device }))
    model:register_module("decoder1", nn.Linear(latent, 8, { seed = 44, device = device }))
    model:register_module("decoder2", nn.Linear(8, features, { seed = 45, device = device }))
    local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.05, weight_decay = 0 })
    local initial
    for step = 1, 100 do
        optimizer:zero_grad()
        local noise = sm.randn({ samples, latent }, generator)
        local recon, mean, logvar = model(X, noise)
        local mse = nn.mse_loss(recon, X, { reduction = "sum" }) / X:numel()
        local kl = (-0.5 * (1 + logvar - mean * mean - logvar:exp()):mean(1)):mean()
        local loss = mse + 0.01 * kl
        finite(loss:get())
        if step == 1 then initial = loss:get() end
        loss:backward()
        optimizer:step()
    end
    local final = sm.no_grad(function()
        local noise = sm.randn({ samples, latent }, sm.random.generator(99))
        local recon, mean, logvar = model(X, noise)
        local mse = nn.mse_loss(recon, X, { reduction = "sum" }) / X:numel()
        local kl = (-0.5 * (1 + logvar - mean * mean - logvar:exp()):mean(1)):mean()
        return finite((mse + 0.01 * kl):get())
    end)
    assert(final < initial, "VAE did not improve its loss")
    print(("PASS model VAE (ELBO loss %.6f -> %.6f)"):format(initial, final))
end

-- 6. Recurrent sequence classifiers ----------------------------------------
do
    local samples, time, features = 16, 5, 2
    local values, labels = {}, {}
    for sample = 1, samples do
        local positive = sample % 2 == 1
        for step = 1, time do
            values[#values + 1] = math.sin(sample + step)
            values[#values + 1] = (positive and 0.6 or -0.6)
                + ((sample * 2 + step * 3) % 7 - 3) * 0.02
        end
        labels[sample] = positive and 2 or 1
    end
    local X = sm.tensor(values, { samples, time, features }, options)
    local Y = sm.indices(labels, { samples }, { device = device })
    for _, kind in ipairs({ "LSTM", "GRU" }) do
        local cell = nn[kind](features, 8, { seed = 51, device = device, bias = true })
        local head = nn.Linear(8, 2, { seed = 52, device = device })
        local model = nn.Module(function(_, input)
            local output = cell(input)
            return head(output:select(2, time))
        end)
        model:register_module("cell", cell)
        model:register_module("head", head)
        local initial, final = train(model, function() return nn.cross_entropy(model(X), Y) end, 80, 0.05)
        assert(final < 0.05 and final < initial * 0.2,
            kind .. " classifier did not converge: " .. final)
        print(("PASS model %s sequence classifier (loss %.6f -> %.6f)"):format(kind, initial, final))
    end
end

-- 7. Transformer encoder classifier ----------------------------------------
do
    local samples, time, width, heads = 12, 4, 2, 2
    local values, labels = {}, {}
    for sample = 1, samples do
        local label = (sample % 2) + 1
        for step = 1, time do
            for dimension = 1, width do
                local base = dimension == 1 and (label == 1 and 1 or -1) or (step <= 2 and 1 or -1)
                values[#values + 1] = base + ((sample * 3 + step * 5 + dimension) % 7 - 3) * 0.03
            end
        end
        labels[sample] = label
    end
    local X = sm.tensor(values, { samples, time, width }, options)
    local Y = sm.indices(labels, { samples }, { device = device })
    local model = nn.Module(function(self, input)
        local hidden = self.input(input)
        local attended = self.attention(hidden)
        hidden = self.norm1(hidden + attended)
        local feed = self.expand(hidden)
        feed = nn.gelu(feed)
        feed = self.contract(feed)
        hidden = self.norm2(hidden + feed)
        return self.head(hidden:select(2, 1) + hidden:mean(2))
    end)
    model:register_module("input", nn.Linear(width, 4, { seed = 61, device = device }))
    model:register_module("attention", nn.Attention(4, {
        heads = heads, context = time, seed = 62, device = device, causal = false,
    }))
    model:register_module("norm1", nn.LayerNorm(4, nil, device))
    model:register_module("expand", nn.Linear(4, 8, { seed = 63, device = device }))
    model:register_module("contract", nn.Linear(8, 4, { seed = 64, device = device }))
    model:register_module("norm2", nn.LayerNorm(4, nil, device))
    model:register_module("head", nn.Linear(4, 2, { seed = 65, device = device }))
    local initial, final = train(model, function() return nn.cross_entropy(model(X), Y) end, 100, 0.05)
    assert(final < 0.05 and final < initial * 0.2,
        "Transformer encoder did not converge: " .. final)
    model:eval()
    local compiled = sm.jit(model)
    local eager = sm.no_grad(function() return model(X) end)
    local compiled_output = sm.no_grad(function() return compiled(X) end)
    assert((eager - compiled_output):abs():max():get() < 1e-6, "compiled encoder differs from eager")
    print(("PASS model Transformer encoder (loss %.6f -> %.6f)"):format(initial, final))
end

-- 8. GAN with alternating updates ------------------------------------------
do
    local real = sm.tensor({ 0.8, 0.8, -0.8, 0.8, 0.8, -0.8, -0.8, -0.8 }, { 4, 2 }, options)
    local generator_model = nn.Sequential(
        nn.Linear(4, 16, { seed = 71, device = device }),
        nn.Sigmoid(),
        nn.Linear(16, 2, { seed = 72, device = device }),
        nn.Tanh()
    )
    local discriminator = nn.Sequential(
        nn.Linear(2, 16, { seed = 73, device = device }),
        nn.LeakyReLU(0.2),
        nn.Linear(16, 1, { seed = 74, device = device })
    )
    local opt_g = sm.optim.AdamW(generator_model:parameters(), { lr = 0.02, weight_decay = 0 })
    local opt_d = sm.optim.AdamW(discriminator:parameters(), { lr = 0.02, weight_decay = 0 })
    local last_d, last_g
    for _ = 1, 60 do
        local noise = sm.randn({ 4, 4 }, generator)
        opt_d:zero_grad()
        local fake = generator_model(noise):detach()
        local real_logits = discriminator(real)
        local fake_logits = discriminator(fake)
        local loss_d = (nn.binary_cross_entropy_with_logits(real_logits, sm.ones(real_logits:shape(), options))
            + nn.binary_cross_entropy_with_logits(fake_logits, sm.zeros(fake_logits:shape(), options))) * 0.5
        last_d = finite(loss_d:get())
        loss_d:backward()
        opt_d:step()

        local noise_g = sm.randn({ 4, 4 }, generator)
        opt_g:zero_grad()
        local generated = generator_model(noise_g)
        local loss_g = nn.binary_cross_entropy_with_logits(
            discriminator(generated), sm.ones({ 4, 1 }, options))
        last_g = finite(loss_g:get())
        loss_g:backward()
        opt_g:step()
    end
    assert(last_d > 0.2 and last_d < 1.5, "discriminator loss did not stay near equilibrium: " .. last_d)
    assert(last_g > 0 and last_g < 1.5, "generator loss out of range: " .. last_g)
    local probe = sm.randn({ 4, 4 }, sm.random.generator(123))
    local generated = sm.no_grad(function() return generator_model(probe) end)
    assert(generated:shape()[1] == 4 and generated:shape()[2] == 2)
    assert_finite(generated, "GAN samples")
    print(("PASS model GAN (D %.6f, G %.6f)"):format(last_d, last_g))
end

print("PASS " .. device .. " model conformance: linear, MLP, CNN, autoencoder, VAE, LSTM, GRU, Transformer, GAN")
