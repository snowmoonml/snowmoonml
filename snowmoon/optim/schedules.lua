-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local schedules = {}

local function number(value, name)
    assert(type(value) == "number" and value >= 0 and value < math.huge,
        name .. " must be a finite non-negative number")
    return value
end

local function count(value, name, minimum)
    assert(type(value) == "number" and value >= minimum and value < 2^53 and value % 1 == 0,
        name .. " must be an exact integer >= " .. minimum)
    return value
end

local function options(settings, allowed)
    assert(type(settings) == "table", "expected a schedule options table")
    for name in pairs(settings) do
        assert(allowed[name], "unknown schedule option: " .. tostring(name))
    end
end

local function cosine(initial, minimum, decay_steps, step)
    if step >= decay_steps then return minimum end
    if step == 0 then return initial end
    return minimum + (initial - minimum) * 0.5 * (1 + math.cos(math.pi * step / decay_steps))
end

function schedules.cosine_decay(settings)
    options(settings, { initial_lr = true, min_lr = true, decay_steps = true })
    local initial = number(settings.initial_lr, "initial_lr")
    local minimum = number(settings.min_lr == nil and 0 or settings.min_lr, "min_lr")
    local steps = count(settings.decay_steps, "decay_steps", 1)
    assert(minimum <= initial, "min_lr must be <= initial_lr")
    return function(completed_updates)
        return cosine(initial, minimum, steps, count(completed_updates, "completed_updates", 0))
    end
end

function schedules.warmup_cosine(settings)
    options(settings, { initial_lr = true, peak_lr = true, min_lr = true, warmup_steps = true, total_steps = true })
    local initial = number(settings.initial_lr == nil and 0 or settings.initial_lr, "initial_lr")
    local peak = number(settings.peak_lr, "peak_lr")
    local minimum = number(settings.min_lr == nil and 0 or settings.min_lr, "min_lr")
    local warmup = count(settings.warmup_steps, "warmup_steps", 0)
    local total = count(settings.total_steps, "total_steps", warmup + 1)
    assert(initial <= peak and minimum <= peak, "initial_lr and min_lr must be <= peak_lr")
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        if step < warmup then return initial + (peak - initial) * (step / warmup) end
        return cosine(peak, minimum, total - warmup, step - warmup)
    end
end

function schedules.step_decay(settings)
    options(settings, { initial_lr = true, step_size = true, gamma = true })
    local initial = number(settings.initial_lr, "initial_lr")
    local size = count(settings.step_size, "step_size", 1)
    local gamma = number(settings.gamma == nil and 0.1 or settings.gamma, "gamma")
    assert(gamma <= 1, "gamma must be <= 1")
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        if step < size then return initial end
        return initial * gamma ^ math.floor(step / size)
    end
end

function schedules.linear_decay(settings)
    options(settings, { initial_lr = true, min_lr = true, decay_steps = true })
    local initial = number(settings.initial_lr, "initial_lr")
    local minimum = number(settings.min_lr == nil and 0 or settings.min_lr, "min_lr")
    local steps = count(settings.decay_steps, "decay_steps", 1)
    assert(minimum <= initial, "min_lr must be <= initial_lr")
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        if step >= steps then return minimum end
        return initial + (minimum - initial) * (step / steps)
    end
end

function schedules.warmup_linear(settings)
    options(settings, { initial_lr = true, peak_lr = true, min_lr = true, warmup_steps = true, total_steps = true })
    local initial = number(settings.initial_lr == nil and 0 or settings.initial_lr, "initial_lr")
    local peak = number(settings.peak_lr, "peak_lr")
    local minimum = number(settings.min_lr == nil and 0 or settings.min_lr, "min_lr")
    local warmup = count(settings.warmup_steps, "warmup_steps", 0)
    local total = count(settings.total_steps, "total_steps", warmup + 1)
    assert(initial <= peak and minimum <= peak, "initial_lr and min_lr must be <= peak_lr")
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        if step < warmup then return initial + (peak - initial) * (step / warmup) end
        if step >= total then return minimum end
        return peak + (minimum - peak) * ((step - warmup) / (total - warmup))
    end
end

return schedules
