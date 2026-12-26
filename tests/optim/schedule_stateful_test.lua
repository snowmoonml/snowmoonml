-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local schedules = sm.optim.schedules

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")

local function near(actual, expected, label, tolerance)
    assert(math.abs(actual - expected) <= (tolerance or 1e-12),
        ("%s: expected %.12g got %.12g"):format(label, expected, actual))
end

local base = {
    initial_lr = 0, peak_lr = 1, min_lr = 0.1,
    warmup_steps = 2, stable_steps = 2, decay_steps = 4, decay = "linear",
}
for _, decay in ipairs({ "linear", "cosine", "sqrt" }) do
    local settings = {
        initial_lr = 0.2, peak_lr = 1, min_lr = 0.05,
        warmup_steps = 3, stable_steps = 4, decay_steps = 5, decay = decay,
    }
    local reference = schedules.warmup_stable_decay(settings)
    local stateful = schedules.warmup_stable_decay_stateful(settings)
    for step = 0, 16 do
        near(stateful:value(step), reference(step), decay .. " pure value " .. step)
        near(stateful(step), reference(step), decay .. " callable " .. step)
        near(stateful:current(), reference(step), decay .. " current " .. step)
    end
    assert(stateful:state_dict().completed_updates == 16)
end

local extended_stateless = schedules.warmup_stable_decay({
    initial_lr = 0, peak_lr = 1, min_lr = 0.1,
    warmup_steps = 2, stable_steps = 6, decay_steps = 5, decay = "linear",
})
local stateful = schedules.warmup_stable_decay_stateful(base)
for step = 0, 4 do near(stateful(step), extended_stateless(step), "pre-extension " .. step) end
assert(stateful:extend({ stable_steps = 6, decay_steps = 5 }) == stateful)
for step = 0, 15 do near(stateful:value(step), extended_stateless(step), "post-extension " .. step) end
near(stateful:current(), extended_stateless(4), "extension preserves current lr")
for step = 5, 12 do near(stateful(step), extended_stateless(step), "extended continuation " .. step) end

-- Pure value(), state_dict(), and prepare commit semantics.
local pure = schedules.warmup_stable_decay_stateful(base)
near(pure:value(3), stateful:value(3), "pure value")
assert(pure:state_dict().completed_updates == 0, "value() must not mutate schedule state")
pure(1)
pure(3)
local saved = pure:state_dict()
assert(getmetatable(saved) == nil and saved.format == 1 and saved.completed_updates == 3)
local target = schedules.warmup_stable_decay_stateful(base)
local commit = target:prepare_load_state_dict(saved)
assert(target:state_dict().completed_updates == 0, "prepare_load_state_dict must not mutate before commit")
commit()
assert(target:state_dict().completed_updates == 3)
near(target:current(), pure:current(), "restored current lr")
near(target(4), pure:value(4), "restored continuation")
assert(target:load_state_dict(saved) == target and target:state_dict().completed_updates == 3)

-- Extension-compatible restore accepts a checkpoint saved after extension.
local extended = schedules.warmup_stable_decay_stateful(base)
extended(2)
extended:extend({ stable_steps = 5, decay_steps = 6 })
local extended_saved = extended:state_dict()
local restored_base = schedules.warmup_stable_decay_stateful(base)
restored_base:load_state_dict(extended_saved)
near(restored_base:value(10), extended:value(10), "restored extended schedule value")
assert(restored_base:state_dict().stable_steps == 5 and restored_base:state_dict().decay_steps == 6)

-- Validation and state/checkpoint negative controls.
check.fails("unknown stateful schedule extend option", function()
    pure:extend({ warmup_steps = 4 })
end)
check.fails("stateful schedule extend requires a larger stable_steps or decay_steps", function()
    pure:extend({})
end)
check.fails("stateful schedule stable_steps cannot shrink", function()
    pure:extend({ stable_steps = 1 })
end)
check.fails("stateful schedule decay_steps cannot shrink", function()
    pure:extend({ decay_steps = 3 })
end)
local decayed = schedules.warmup_stable_decay_stateful(base)
decayed(3)
decayed(5)
check.fails("cannot extend WSD after decay has started", function()
    decayed:extend({ stable_steps = 8 })
end)
assert(decayed:state_dict().stable_steps == 2, "failed extension must not mutate schedule")
local backwards = schedules.warmup_stable_decay_stateful(base)
backwards(4)
check.fails("stateful schedule completed_updates cannot move backwards", function()
    backwards(3)
end)
assert(backwards:state_dict().completed_updates == 4)
check.fails("completed_updates must be an exact integer", function()
    backwards(-1)
end)
local invalid = {}
for key, value in pairs(saved) do invalid[key] = value end
invalid.format = 2
check.fails("unsupported stateful schedule state format", function()
    pure:prepare_load_state_dict(invalid)
end)
local unknown = {}
for key, value in pairs(saved) do unknown[key] = value end
unknown.extra = 1
check.fails("unknown stateful schedule state field", function()
    pure:prepare_load_state_dict(unknown)
end)
local mismatch_peak = {}
for key, value in pairs(saved) do mismatch_peak[key] = value end
mismatch_peak.peak_lr = 2
check.fails("stateful schedule settings mismatch", function()
    pure:prepare_load_state_dict(mismatch_peak)
end)
local mismatch_decay = {}
for key, value in pairs(saved) do mismatch_decay[key] = value end
mismatch_decay.decay = "cosine"
check.fails("stateful schedule settings mismatch", function()
    pure:prepare_load_state_dict(mismatch_decay)
end)
local shrink_saved = {}
for key, value in pairs(saved) do shrink_saved[key] = value end
shrink_saved.stable_steps = 1
check.fails("stateful schedule settings mismatch", function()
    pure:prepare_load_state_dict(shrink_saved)
end)
local bad_completed = {}
for key, value in pairs(saved) do bad_completed[key] = value end
bad_completed.completed_updates = 1.5
check.fails("stateful schedule completed_updates must be an exact integer", function()
    pure:prepare_load_state_dict(bad_completed)
end)
assert(pure:state_dict().completed_updates == 3, "failed restores must not mutate schedule")

-- Checkpoint contract with model, optimizer, and an extended/resumed schedule.
local function make_model()
    return sm.nn.Linear(2, 1, { seed = 23, device = device })
end
local x = sm.tensor({ 0.5, -1.0 }, { 1, 2 }, { device = device, dtype = "float32" })
local y = sm.tensor({ 0.25 }, { 1, 1 }, { device = device, dtype = "float32" })
local function train_step(model, optimizer, schedule, completed)
    optimizer:zero_grad()
    local prediction = model(x)
    local difference = prediction - y
    local loss = (difference * difference):sum()
    loss:backward()
    optimizer:step(schedule(completed))
    return loss:get()
end
local config = { initial_lr = 0.01, peak_lr = 0.05, min_lr = 0.005,
    warmup_steps = 1, stable_steps = 2, decay_steps = 4, decay = "linear" }
local model_a = make_model()
local optimizer_a = sm.optim.AdamW(model_a:parameters(), { lr = 0.01 })
local schedule_a = schedules.warmup_stable_decay_stateful(config)
for completed = 0, 2 do train_step(model_a, optimizer_a, schedule_a, completed) end
schedule_a:extend({ stable_steps = 4, decay_steps = 6 })
local checkpoint_path = os.tmpname()
os.remove(checkpoint_path)
sm.checkpoint.save(checkpoint_path, { model = model_a, optimizer = optimizer_a, schedule = schedule_a },
    { overwrite = true })
local saved_after_extend = schedule_a:state_dict()
for completed = 3, 7 do train_step(model_a, optimizer_a, schedule_a, completed) end
local final_loss_a = sm.no_grad(function()
    local d = model_a(x) - y
    return (d * d):sum():get()
end)

local model_b = make_model()
local optimizer_b = sm.optim.AdamW(model_b:parameters(), { lr = 0.01 })
local schedule_b = schedules.warmup_stable_decay_stateful(config)
sm.checkpoint.load(checkpoint_path, { model = model_b, optimizer = optimizer_b, schedule = schedule_b })
os.remove(checkpoint_path)
local loaded_state = schedule_b:state_dict()
assert(loaded_state.stable_steps == saved_after_extend.stable_steps
    and loaded_state.decay_steps == saved_after_extend.decay_steps
    and loaded_state.completed_updates == saved_after_extend.completed_updates)
for completed = 3, 7 do train_step(model_b, optimizer_b, schedule_b, completed) end
local final_loss_b = sm.no_grad(function()
    local d = model_b(x) - y
    return (d * d):sum():get()
end)
local parameter_error = 0
for index, parameter in ipairs(model_a:parameters()) do
    local error_value = (parameter - model_b:parameters()[index]):abs():max():get()
    if error_value > parameter_error then parameter_error = error_value end
end
near(final_loss_a, final_loss_b, "schedule checkpoint resume loss", 1e-6)
assert(parameter_error <= 1e-6, "schedule checkpoint resume parameter error: " .. parameter_error)
assert(schedule_b:state_dict().completed_updates == schedule_a:state_dict().completed_updates)

print(("PASS %s stateful WSD schedule extension/restore, validation, and checkpoint resume parity"):format(device))
