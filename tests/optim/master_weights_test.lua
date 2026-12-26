-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }

local values = { 1.25, -0.5, 0.75, 2.0 }
local grad_values = { 0.5, -1.0, 0.25, 2.0 }
local function low_precision(source)
    return source:detach():cast("bfloat16"):requires_grad_()
end
local source = low_precision(sm.tensor(values, { 2, 2 }, options))
local master_weights = sm.optim.MasterWeights({ source })
local masters = master_weights:parameters()
assert(#masters == 1 and masters[1]:dtype() == "float32" and masters[1]:shape()[1] == 2
    and masters[1]:shape()[2] == 2 and masters[1]:requires_grad())
assert(masters[1]:device() == device and (masters[1] - source:cast("float32")):abs():max():get() == 0)

master_weights:load_from_model()
sm.no_grad(function() source:copy_(source:cast("float32"):add(0.5):cast("bfloat16")) end)
master_weights:load_from_model()
assert((masters[1] - source:cast("float32")):abs():max():get() == 0)

source.grad = sm.tensor(grad_values, { 2, 2 }, options):cast("bfloat16")
master_weights:sync_gradients()
assert(masters[1].grad:dtype() == "float32" and #masters[1].grad:shape() == 2)
assert((masters[1].grad - sm.tensor(grad_values, { 2, 2 }, options)):abs():max():get() == 0)

-- Match a plain FP32 optimizer update, then round masters back to the low-precision model.
local plain = sm.tensor(source:cast("float32"):to_table({ flat = true }), { 2, 2 }, options):requires_grad_()
plain.grad = masters[1].grad:clone()
local master_optimizer = sm.optim.AdamW(masters, { lr = 0.1 })
local plain_optimizer = sm.optim.AdamW({ plain }, { lr = 0.1 })
master_optimizer:step()
plain_optimizer:step()
assert((masters[1] - plain):abs():max():get() <= 1e-6, "master and plain AdamW updates differ")
master_weights:copy_to_model()
assert((source:cast("float32") - masters[1]:cast("bfloat16"):cast("float32")):abs():max():get() == 0,
    "copy_to_model did not round master values into the model dtype")

-- Invalid gradients reject before mutating any master gradient.
local before = masters[1].grad:clone()
source.grad = sm.tensor({ 1, 2, 3 }, { 3 }, options)
check.fails("gradient shape mismatch", function() master_weights:sync_gradients() end)
assert((masters[1].grad - before):abs():max():get() == 0)
source.grad = sm.indices({ 1, 2, 3, 4 }, { 2, 2 }, options)
check.fails("gradient must be floating-point", function() master_weights:sync_gradients() end)
assert((masters[1].grad - before):abs():max():get() == 0)
source.grad = nil
master_weights:sync_gradients()
assert(masters[1].grad == nil)

-- Checkpoint masters separately from the low-precision model.
-- GradScaler composes with master gradients and keeps optimizer updates in FP32.
do
    local scaled_source = low_precision(sm.tensor(values, { 2, 2 }, options))
    local scaled_masters = sm.optim.MasterWeights({ scaled_source })
    local master = scaled_masters:parameters()[1]
    local scaled_optimizer = sm.optim.AdamW({ master }, { lr = 0.1 })
    local reference = sm.tensor(values, { 2, 2 }, options):requires_grad_()
    reference.grad = sm.tensor(grad_values, { 2, 2 }, options)
    local reference_optimizer = sm.optim.AdamW({ reference }, { lr = 0.1 })
    local scaler = sm.optim.GradScaler({ initial_scale = 1024 })
    scaled_source.grad = sm.tensor(grad_values, { 2, 2 }, options):mul_(1024)
    scaled_masters:sync_gradients()
    assert(scaler:step(scaled_optimizer) == true)
    reference_optimizer:step()
    assert((master - reference):abs():max():get() <= 1e-6, "GradScaler MasterWeights update differs")
    assert(scaler:get_scale() == 1024)
    scaled_source.grad = sm.full({ 2, 2 }, 0 / 0, options)
    scaled_masters:sync_gradients()
    local before = master:clone()
    assert(scaler:step(scaled_optimizer) == false)
    assert((master - before):abs():max():get() == 0, "overflow GradScaler step changed master weights")
    assert(scaler:get_scale() == 512)
    scaled_masters:copy_to_model()
    assert(scaled_source:dtype() == "bfloat16")
end

local state = master_weights:state_dict()
local restored_values = source:cast("float32"):clone():add(7)
local restored_source = low_precision(restored_values)
local restored = sm.optim.MasterWeights({ restored_source })
local restore_state = restored:state_dict()
local cloned = restored:state_dict()
cloned.values[1].value:add_(3)
restored:load_state_dict(state)
assert((restored:parameters()[1] - masters[1]):abs():max():get() == 0)
check.fails("shape mismatch", function()
    local invalid = restored:state_dict()
    invalid.values[1].shape = { 4 }
    restored:prepare_load_state_dict(invalid)
end)
check.fails("unknown MasterWeights state field", function()
    local invalid = restored:state_dict()
    invalid.extra = true
    restored:prepare_load_state_dict(invalid)
end)
check.fails("independent storage", function() sm.optim.MasterWeights({ source, source }) end)
check.fails("at least one parameter", function() sm.optim.MasterWeights({}) end)
check.fails("unknown MasterWeights option", function() sm.optim.MasterWeights({ source }, { extra = true }) end)
check.fails("MasterWeights dtype must be float32 or float64", function()
    sm.optim.MasterWeights({ source }, { dtype = "bfloat16" })
end)
do
    local double_source = sm.tensor({ 1.25, -0.5 }, { 2 }, { device = device, dtype = "float64" }):requires_grad_()
    check.fails("float64 parameters require float64 masters", function()
        sm.optim.MasterWeights({ double_source })
    end)
    local wide = sm.optim.MasterWeights({ source, double_source }, { dtype = "float64" })
    local wide_masters = wide:parameters()
    assert(wide_masters[1]:dtype() == "float64" and wide_masters[2]:dtype() == "float64")
    assert((wide_masters[2] - double_source):abs():max():get() == 0)
    double_source.grad = sm.tensor({ 0.25, -1.5 }, { 2 }, { device = device, dtype = "float64" })
    source.grad = sm.tensor(grad_values, { 2, 2 }, options):cast("bfloat16")
    wide:sync_gradients()
    assert(wide_masters[2].grad:dtype() == "float64")
    assert(math.abs(wide_masters[2].grad:get(1) - 0.25) == 0)
    assert(wide_masters[1].grad:dtype() == "float64")
    local state64 = wide:state_dict()
    assert(state64.dtype == "float64" and state64.values[2].value:dtype() == "float64")
    local restored64 = sm.optim.MasterWeights({ source, sm.zeros({ 2 }, { device = device, dtype = "float64" }) },
        { dtype = "float64" })
    restored64:load_state_dict(state64)
    assert((restored64:parameters()[2] - double_source):abs():max():get() == 0)
    check.fails("master dtype mismatch", function()
        restored64:load_state_dict(master_weights:state_dict())
    end)
end

local path = os.tmpname()
os.remove(path)
sm.checkpoint.save(path, { master = restored }, { overwrite = true })
local resumed = sm.optim.MasterWeights({ low_precision(sm.zeros({ 2, 2 }, options)) })
sm.checkpoint.load(path, { master = resumed })
assert((resumed:parameters()[1] - masters[1]):abs():max():get() == 0)
restored:copy_to_model()
sm.no_grad(function() source:copy_(restored_source) end)
assert((source:cast("float32") - restored_source:cast("float32")):abs():max():get() == 0)
os.remove(path)

print("PASS " .. device .. " master-weight conversion, gradient sync, optimizer parity, atomic validation, and checkpoint state")
