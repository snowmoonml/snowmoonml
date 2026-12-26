-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }
local function scalar(value)
    return sm.tensor({ value }, { 1 }, options):requires_grad_()
end

local p, q = scalar(1), scalar(1)
local half_one = sm.ones({ 1 }, { dtype = "float16", device = device })
local function product()
    return p:cast("float16"):matmul(half_one)
end

local scaler = sm.optim.GradScaler({ growth_interval = 2 })
local optimizer = sm.optim.AdamW({ p, q }, { lr = 0.01, weight_decay = 0 })

-- A cotangent smaller than binary16's least subnormal disappears without scaling.
local unscaled_loss = product() * 2^-26
unscaled_loss:backward()
assert(p.grad:get(1) == 0)
optimizer:zero_grad()
scaler:scale(product() * 2^-26 + q:sum() / 4):backward()
local scaled = p.grad
local gradients = scaler:unscale({ scaled, q.grad })
assert(gradients[1]:get(1) == 2^-26 and gradients[2]:get(1) == 0.25)
assert(p.grad == scaled and p.grad:get(1) == 2^-10)
assert(scaler:step(optimizer))

optimizer:zero_grad()
local before = optimizer:state_dict()
local old_p, old_q = p:get(1), q:get(1)
local version_p, version_q = p:version(), q:version()
scaler:scale(product() + q:sum() / 4):backward()
assert(p.grad:get(1) == math.huge and q.grad:get(1) == 16384)
assert(scaler:step(optimizer) == false)
assert(scaler:get_scale() == 32768)
assert(p:version() == version_p and q:version() == version_q and p:get(1) == old_p and q:get(1) == old_q)
local after = optimizer:state_dict()
for i = 1, 2 do
    assert(before.states[i].step == after.states[i].step)
    assert(before.states[i].first:get(1) == after.states[i].first:get(1))
    assert(before.states[i].second:get(1) == after.states[i].second:get(1))
end

optimizer:zero_grad()
-- Both microbatches use the same scale, and it advances once after the update.
for _ = 1, 2 do scaler:scale(product() / 2 + q:sum() / 8):backward() end
assert(scaler:get_scale() == 32768)
assert(scaler:step(optimizer))
assert(scaler:state_dict().growth_tracker == 1)

local path = os.tmpname()
os.remove(path)
sm.checkpoint.save(path, { scaler = scaler })
local restored = sm.optim.GradScaler({ growth_interval = 2 })
sm.checkpoint.load(path, { scaler = restored })
os.remove(path)
assert(restored:get_scale() == 32768 and restored:state_dict().growth_tracker == 1)

optimizer:zero_grad()
restored:scale(product() + q:sum() / 4):backward()
assert(restored:step(optimizer, { max_grad_norm = 0.5 }))
assert(restored:get_scale() == 65536 and optimizer:state_dict().states[1].step == 3)
assert(restored:unscale({ sm.full({ 2 }, 0 / 0, options) }) == nil)
local view = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, options):transpose(1, 2)
local unscaled = restored:unscale({ false, view })
assert(unscaled[1] == false)
check.tensor(unscaled[2], { 2, 2 }, { 1 / 65536, 3 / 65536, 2 / 65536, 4 / 65536 }, 0)
check.fails("GradScaler requires at least one gradient", function() restored:unscale({ false }) end)

do
    local unscaled_values = { 2.0, 1.0, 0.5, 3.0 }
    local scaled_values = { 2048.0, 1024.0, 512.0, 3072.0 }
    local constructors = {
        { "SGD", function(parameters) return sm.optim.SGD(parameters, { lr = 0.1 }) end },
        { "Adam", function(parameters) return sm.optim.Adam(parameters, { lr = 0.1 }) end },
        { "AdamW", function(parameters) return sm.optim.AdamW(parameters, { lr = 0.1 }) end },
        { "Adamax", function(parameters) return sm.optim.Adamax(parameters, { lr = 0.1 }) end },
        { "NAdam", function(parameters) return sm.optim.NAdam(parameters, { lr = 0.1 }) end },
        { "Adadelta", function(parameters) return sm.optim.Adadelta(parameters, { lr = 0.1 }) end },
        { "Adafactor", function(parameters) return sm.optim.Adafactor(parameters, { lr = 0.1 }) end },
        { "Shampoo", function(parameters) return sm.optim.Shampoo(parameters, { lr = 0.1 }) end },
        { "Muon", function(parameters) return sm.optim.Muon(parameters, { lr = 0.1 }) end },
        { "SOAP", function(parameters) return sm.optim.SOAP(parameters, { lr = 0.1 }) end },
    }
    for _, entry in ipairs(constructors) do
        local name, construct = entry[1], entry[2]
        local plain = sm.tensor({ 1, 0.5, 0.2, 1.5 }, { 2, 2 }, options):requires_grad_()
        local scaled = plain:clone():detach():requires_grad_()
        local plain_optimizer, scaled_optimizer = construct({ plain }), construct({ scaled })
        plain.grad = sm.tensor(unscaled_values, { 2, 2 }, options)
        scaled.grad = sm.tensor(scaled_values, { 2, 2 }, options)
        local scaler = sm.optim.GradScaler({ initial_scale = 1024 })
        assert(scaler:step(scaled_optimizer) == true, name .. " GradScaler step should succeed")
        plain_optimizer:step()
        assert((plain - scaled):abs():max():get() <= 1e-5, name .. " GradScaler update differs from plain optimizer")
        local before = assert(scaled:clone():detach():to("cpu"):to_table({ flat = true }))
        scaled.grad = sm.full({ 2, 2 }, 0 / 0, options)
        assert(scaler:step(scaled_optimizer) == false, name .. " GradScaler should skip non-finite gradients")
        local after = assert(scaled:clone():detach():to("cpu"):to_table({ flat = true }))
        assert(table.concat(before) == table.concat(after), name .. " failed GradScaler step changed parameters")
        assert(scaler:get_scale() == 512, name .. " GradScaler should back off scale")
    end
end

do
    local left = sm.tensor({ 1 }, { 1 }, options):requires_grad_()
    local right = sm.tensor({ 1 }, { 1 }, options):requires_grad_()
    local reference_left = sm.tensor({ 1 }, { 1 }, options):requires_grad_()
    local reference_right = sm.tensor({ 1 }, { 1 }, options):requires_grad_()
    local scaled_optimizer = sm.optim.SGD({ left, right }, { lr = 0.1 })
    local reference_optimizer = sm.optim.SGD({ reference_left, reference_right }, { lr = 0.1 })
    local scaler = sm.optim.GradScaler({ initial_scale = 4 })
    left.grad = sm.tensor({ 8 }, { 1 }, options)
    right.grad = sm.tensor({ -2 }, { 1 }, options)
    reference_left.grad = sm.tensor({ 0.5 }, { 1 }, options)
    reference_right.grad = sm.tensor({ -0.5 }, { 1 }, options)
    assert(scaler:step(scaled_optimizer, { max_grad_value = 0.5 }))
    reference_optimizer:step()
    check.tensor(left, { 1 }, reference_left:to_table({ flat = true }), 1e-7)
    check.tensor(right, { 1 }, reference_right:to_table({ flat = true }), 1e-7)
    check.fails("max_grad_value must be finite and non-negative", function()
        scaler:step(scaled_optimizer, { max_grad_value = -1 })
    end)
    check.fails("max_grad_value must be finite and non-negative", function()
        scaler:step(scaled_optimizer, { max_grad_value = math.huge })
    end)
    local norm_left = sm.tensor({ 1 }, { 1 }, options):requires_grad_()
    local norm_right = sm.tensor({ 1 }, { 1 }, options):requires_grad_()
    local norm_ref_left = sm.tensor({ 1 }, { 1 }, options):requires_grad_()
    local norm_ref_right = sm.tensor({ 1 }, { 1 }, options):requires_grad_()
    local norm_optimizer = sm.optim.SGD({ norm_left, norm_right }, { lr = 0.1 })
    local norm_reference = sm.optim.SGD({ norm_ref_left, norm_ref_right }, { lr = 0.1 })
    local norm_scaler = sm.optim.GradScaler({ initial_scale = 4 })
    norm_left.grad = sm.tensor({ 8 }, { 1 }, options)
    norm_right.grad = sm.tensor({ -4 }, { 1 }, options)
    norm_ref_left.grad = sm.tensor({ 1 }, { 1 }, options)
    norm_ref_right.grad = sm.tensor({ -0.5 }, { 1 }, options)
    assert(norm_scaler:step(norm_optimizer, { max_grad_norm = 1.5, norm_type = 1 }))
    norm_reference:step()
    check.tensor(norm_left, { 1 }, norm_ref_left:to_table({ flat = true }), 1e-7)
    check.tensor(norm_right, { 1 }, norm_ref_right:to_table({ flat = true }), 1e-7)
    check.fails("norm_type must be positive finite or math.huge", function()
        norm_scaler:step(norm_optimizer, { max_grad_norm = 1, norm_type = 0 })
    end)
    check.fails("GradScaler norm_type requires max_grad_norm", function()
        norm_scaler:step(norm_optimizer, { norm_type = 1 })
    end)
end

do
    local left = sm.tensor({ 1 }, { 1 }, options):requires_grad_()
    local right = sm.tensor({ 1 }, { 1 }, options):requires_grad_()
    local optimizer = sm.optim.SGD({ left, right }, { lr = 0.1 })
    local scaler = sm.optim.GradScaler({ initial_scale = 4 })
    left.grad = sm.tensor({ 8 }, { 1 }, options)
    right.grad = sm.tensor({ -2 }, { 1 }, options)
    local left_grad, right_grad = left.grad, right.grad
    assert(scaler:unscale_(optimizer) == true)
    assert(left.grad == left_grad and right.grad == right_grad)
    check.tensor(left.grad, { 1 }, { 2 }, 0)
    check.tensor(right.grad, { 1 }, { -0.5 }, 0)
    check.fails("GradScaler unscale_ has already been called for this optimizer", function()
        scaler:unscale_(optimizer)
    end)
    assert(scaler:step(optimizer) == true)
    check.tensor(left, { 1 }, { 0.8 }, 1e-6)
    check.tensor(right, { 1 }, { 1.05 }, 1e-6)
    assert(scaler:get_scale() == 4)

    local bad = sm.tensor({ 1 }, { 1 }, options):requires_grad_()
    local bad_optimizer = sm.optim.SGD({ bad }, { lr = 0.1 })
    local bad_scaler = sm.optim.GradScaler({ initial_scale = 4 })
    bad.grad = sm.tensor({ math.huge }, { 1 }, options)
    local bad_grad = bad.grad
    assert(bad_scaler:unscale_(bad_optimizer) == false)
    assert(bad.grad == bad_grad and bad.grad:get(1) == math.huge and bad:get(1) == 1)
    assert(bad_scaler:step(bad_optimizer) == false and bad:get(1) == 1 and bad_scaler:get_scale() == 2)
    check.fails("GradScaler unscale_ requires a Snowmoon optimizer", function()
        bad_scaler:unscale_(nil)
    end)
    local missing = sm.tensor({ 1 }, { 1 }, options):requires_grad_()
    check.fails("GradScaler requires at least one gradient", function()
        bad_scaler:unscale_(sm.optim.SGD({ missing }, { lr = 0.1 }))
    end)
    local reset = sm.tensor({ 1 }, { 1 }, options):requires_grad_()
    local reset_optimizer = sm.optim.SGD({ reset }, { lr = 0.1 })
    local reset_scaler = sm.optim.GradScaler({ initial_scale = 4 })
    reset.grad = sm.tensor({ 4 }, { 1 }, options)
    assert(reset_scaler:unscale_(reset_optimizer) == true)
    reset_scaler:update(true)
    reset.grad = sm.tensor({ 4 }, { 1 }, options)
    assert(reset_scaler:unscale_(reset_optimizer) == true)
    check.tensor(reset.grad, { 1 }, { 1 }, 0)
end

do
    -- Edits between unscale_ and step are revalidated on the applied gradients.
    local edited = scalar(1)
    local optimizer = sm.optim.SGD({ edited }, { lr = 0.1 })
    local scaler = sm.optim.GradScaler({ initial_scale = 4 })
    scaler:scale(edited:sum()):backward()
    assert(scaler:unscale_(optimizer) == true)
    edited.grad:fill_(0 / 0)
    local before, scale_before = edited:get(1), scaler:get_scale()
    assert(scaler:step(optimizer) == false)
    assert(edited:get(1) == before and scaler:get_scale() == scale_before * 0.5)
    edited.grad:fill_(8)
    assert(scaler:unscale_(optimizer) == true)
    edited.grad:fill_(math.huge)
    assert(scaler:step(optimizer, { max_grad_norm = 1, max_grad_value = 0.5 }) == false)
    assert(edited:get(1) == before and scaler:get_scale() == scale_before * 0.25)

    local replaced = scalar(1)
    local replaced_optimizer = sm.optim.SGD({ replaced }, { lr = 0.1 })
    local replaced_scaler = sm.optim.GradScaler({ initial_scale = 4 })
    replaced_scaler:scale(replaced:sum()):backward()
    assert(replaced_scaler:unscale_(replaced_optimizer) == true)
    replaced.grad = sm.tensor({ 2 }, { 1 }, options)
    assert(replaced_scaler:step(replaced_optimizer) == true)
    assert(math.abs(replaced:get(1) - 0.8) < 1e-6)

    local clipped = scalar(1)
    local clipped_optimizer = sm.optim.SGD({ clipped }, { lr = 0.1 })
    local clipped_scaler = sm.optim.GradScaler({ initial_scale = 4 })
    clipped_scaler:scale(clipped:sum()):backward()
    assert(clipped_scaler:unscale_(clipped_optimizer) == true)
    clipped.grad:mul_(3)
    assert(clipped_scaler:step(clipped_optimizer) == true)
    assert(math.abs(clipped:get(1) - 0.7) < 1e-6)
end

do
    local function make(seed)
        return sm.tensor({ 1 + seed, 2 - seed }, { 2 }, options):requires_grad_()
    end
    local left, right = make(0), make(0)
    local reference_left, reference_right = make(0), make(0)
    local optimizer = sm.optim.AdamW({ left, right }, { lr = 0.05 })
    local reference_optimizer = sm.optim.AdamW({ reference_left, reference_right }, { lr = 0.05 })
    local scaler = sm.optim.GradScaler({ initial_scale = 8 })
    local scaled_left = sm.tensor({ 8, -4 }, { 2 }, options)
    local scaled_right = sm.tensor({ 16, 24 }, { 2 }, options)
    local left_snapshot, right_snapshot = scaled_left:clone(), scaled_right:clone()
    reference_left.grad = sm.tensor({ 1, -0.5 }, { 2 }, options)
    reference_right.grad = sm.tensor({ 2, 3 }, { 2 }, options)
    assert(scaler:step_with_grads(optimizer, { scaled_left, scaled_right }))
    reference_optimizer:step()
    check.tensor(left, { 2 }, reference_left:to_table({ flat = true }), 1e-6)
    check.tensor(right, { 2 }, reference_right:to_table({ flat = true }), 1e-6)
    assert((scaled_left - left_snapshot):abs():max():get() == 0
        and (scaled_right - right_snapshot):abs():max():get() == 0)
    local before_left = left:clone()
    assert(scaler:step_with_grads(optimizer, { sm.full({ 2 }, 0 / 0, options), false }) == false)
    assert((left - before_left):abs():max():get() == 0 and scaler:get_scale() == 4)
    assert(scaler:step_with_grads(optimizer, { false, scaled_left }, { max_grad_value = 0.5, lr = 0.1 }))
    check.fails("GradScaler gradients must match optimizer parameters", function()
        scaler:step_with_grads(optimizer, { scaled_left })
    end)
    check.fails("gradient must match its optimizer parameter", function()
        scaler:step_with_grads(optimizer, { sm.tensor({ 1 }, { 1 }, options), false })
    end)
    check.fails("GradScaler expects float32 gradients", function()
        scaler:step_with_grads(optimizer, { sm.tensor({ 1, 2 }, { 2 }, { device = device, dtype = "float64" }), false })
    end)
    check.fails("GradScaler requires at least one gradient", function()
        scaler:step_with_grads(optimizer, { false, false })
    end)
    local pending = sm.tensor({ 1 }, { 1 }, options):requires_grad_()
    local pending_optimizer = sm.optim.SGD({ pending }, { lr = 0.1 })
    local pending_scaler = sm.optim.GradScaler({ initial_scale = 4 })
    pending.grad = sm.tensor({ 4 }, { 1 }, options)
    assert(pending_scaler:unscale_(pending_optimizer) == true)
    check.fails("step_with_grads cannot follow unscale_", function()
        pending_scaler:step_with_grads(pending_optimizer, { sm.tensor({ 1 }, { 1 }, options) })
    end)
    pending_scaler:load_state_dict(pending_scaler:state_dict())
    assert(pending_scaler:step_with_grads(pending_optimizer, { sm.tensor({ 1 }, { 1 }, options) }))
end
print("PASS " .. device .. " loss scaling underflow, overflow skip, accumulation, clipping, growth, checkpoint restore, unscale_, explicit-gradient step, and optimizer coverage")
