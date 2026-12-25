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

function schedules.constant(settings)
    options(settings, { initial_lr = true })
    local initial = number(settings.initial_lr, "initial_lr")
    return function(completed_updates)
        count(completed_updates, "completed_updates", 0)
        return initial
    end
end

function schedules.warmup_constant(settings)
    options(settings, { initial_lr = true, peak_lr = true, warmup_steps = true })
    local initial = number(settings.initial_lr == nil and 0 or settings.initial_lr, "initial_lr")
    local peak = number(settings.peak_lr, "peak_lr")
    local warmup = count(settings.warmup_steps, "warmup_steps", 0)
    assert(initial <= peak, "initial_lr must be <= peak_lr")
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        if step < warmup then return initial + (peak - initial) * (step / warmup) end
        return peak
    end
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

function schedules.exponential_decay(settings)
    options(settings, { initial_lr = true, min_lr = true, gamma = true })
    local initial = number(settings.initial_lr, "initial_lr")
    local minimum = number(settings.min_lr == nil and 0 or settings.min_lr, "min_lr")
    local gamma = number(settings.gamma == nil and 0.9 or settings.gamma, "gamma")
    assert(minimum <= initial, "min_lr must be <= initial_lr")
    assert(gamma <= 1, "gamma must be <= 1")
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        local value = initial * gamma ^ step
        return math.max(minimum, value)
    end
end

function schedules.polynomial_decay(settings)
    options(settings, { initial_lr = true, min_lr = true, decay_steps = true, power = true })
    local initial = number(settings.initial_lr, "initial_lr")
    local minimum = number(settings.min_lr == nil and 0 or settings.min_lr, "min_lr")
    local steps = count(settings.decay_steps, "decay_steps", 1)
    local power = number(settings.power == nil and 1 or settings.power, "power")
    assert(power > 0, "power must be positive")
    assert(minimum <= initial, "min_lr must be <= initial_lr")
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        if step >= steps then return minimum end
        return minimum + (initial - minimum) * (1 - step / steps) ^ power
    end
end

function schedules.warmup_exponential(settings)
    options(settings, { initial_lr = true, peak_lr = true, min_lr = true, warmup_steps = true, gamma = true })
    local initial = number(settings.initial_lr == nil and 0 or settings.initial_lr, "initial_lr")
    local peak = number(settings.peak_lr, "peak_lr")
    local minimum = number(settings.min_lr == nil and 0 or settings.min_lr, "min_lr")
    local warmup = count(settings.warmup_steps, "warmup_steps", 0)
    local gamma = number(settings.gamma == nil and 0.9 or settings.gamma, "gamma")
    assert(initial <= peak and minimum <= peak, "initial_lr and min_lr must be <= peak_lr")
    assert(gamma <= 1, "gamma must be <= 1")
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        if step < warmup then return initial + (peak - initial) * (step / warmup) end
        return math.max(minimum, peak * gamma ^ (step - warmup))
    end
end

function schedules.warmup_step(settings)
    options(settings, { initial_lr = true, peak_lr = true, min_lr = true,
        warmup_steps = true, step_size = true, gamma = true })
    local initial = number(settings.initial_lr == nil and 0 or settings.initial_lr, "initial_lr")
    local peak = number(settings.peak_lr, "peak_lr")
    local minimum = number(settings.min_lr == nil and 0 or settings.min_lr, "min_lr")
    local warmup = count(settings.warmup_steps, "warmup_steps", 0)
    local size = count(settings.step_size, "step_size", 1)
    local gamma = number(settings.gamma == nil and 0.1 or settings.gamma, "gamma")
    assert(initial <= peak and minimum <= peak, "initial_lr and min_lr must be <= peak_lr")
    assert(gamma <= 1, "gamma must be <= 1")
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        if step < warmup then return initial + (peak - initial) * (step / warmup) end
        local offset = step - warmup
        return math.max(minimum, peak * gamma ^ math.floor(offset / size))
    end
end

function schedules.cosine_restarts(settings)
    options(settings, { initial_lr = true, min_lr = true, period_steps = true })
    local initial = number(settings.initial_lr, "initial_lr")
    local minimum = number(settings.min_lr == nil and 0 or settings.min_lr, "min_lr")
    local period = count(settings.period_steps, "period_steps", 1)
    assert(minimum <= initial, "min_lr must be <= initial_lr")
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        local phase = step % period
        return minimum + (initial - minimum) * 0.5 * (1 + math.cos(2 * math.pi * phase / period))
    end
end

function schedules.warmup_cosine_restarts(settings)
    options(settings, { initial_lr = true, peak_lr = true, min_lr = true,
        warmup_steps = true, period_steps = true })
    local initial = number(settings.initial_lr == nil and 0 or settings.initial_lr, "initial_lr")
    local peak = number(settings.peak_lr, "peak_lr")
    local minimum = number(settings.min_lr == nil and 0 or settings.min_lr, "min_lr")
    local warmup = count(settings.warmup_steps, "warmup_steps", 0)
    local period = count(settings.period_steps, "period_steps", 1)
    assert(initial <= peak and minimum <= peak, "initial_lr and min_lr must be <= peak_lr")
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        if step < warmup then return initial + (peak - initial) * (step / warmup) end
        local phase = (step - warmup) % period
        return minimum + (peak - minimum) * 0.5 * (1 + math.cos(2 * math.pi * phase / period))
    end
end

function schedules.warmup_polynomial(settings)
    options(settings, { initial_lr = true, peak_lr = true, min_lr = true,
        warmup_steps = true, total_steps = true, power = true })
    local initial = number(settings.initial_lr == nil and 0 or settings.initial_lr, "initial_lr")
    local peak = number(settings.peak_lr, "peak_lr")
    local minimum = number(settings.min_lr == nil and 0 or settings.min_lr, "min_lr")
    local warmup = count(settings.warmup_steps, "warmup_steps", 0)
    local total = count(settings.total_steps, "total_steps", warmup + 1)
    local power = number(settings.power == nil and 1 or settings.power, "power")
    assert(power > 0, "power must be positive")
    assert(initial <= peak and minimum <= peak, "initial_lr and min_lr must be <= peak_lr")
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        if step < warmup then return initial + (peak - initial) * (step / warmup) end
        if step >= total then return minimum end
        return minimum + (peak - minimum) * (1 - (step - warmup) / (total - warmup)) ^ power
    end
end

function schedules.inverse_sqrt(settings)
    options(settings, { initial_lr = true })
    local initial = number(settings.initial_lr, "initial_lr")
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        return initial / math.sqrt(math.max(1, step))
    end
end

function schedules.warmup_inverse_sqrt(settings)
    options(settings, { initial_lr = true, peak_lr = true, warmup_steps = true })
    local initial = number(settings.initial_lr == nil and 0 or settings.initial_lr, "initial_lr")
    local peak = number(settings.peak_lr, "peak_lr")
    local warmup = count(settings.warmup_steps, "warmup_steps", 0)
    assert(initial <= peak, "initial_lr must be <= peak_lr")
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        if warmup == 0 or step >= warmup then
            if step <= 0 then return peak end
            local effective = warmup == 0 and 1 or warmup
            return peak * math.sqrt(effective / step)
        end
        return initial + (peak - initial) * (step / warmup)
    end
end

function schedules.multistep_decay(settings)
    options(settings, { initial_lr = true, milestones = true, gamma = true })
    local initial = number(settings.initial_lr, "initial_lr")
    local milestones = settings.milestones
    assert(type(milestones) == "table", "milestones must be a dense array of positive integers")
    local copy, milestone_count = {}, 0
    for key, value in pairs(milestones) do
        assert(type(key) == "number" and key >= 1 and key <= #milestones and key % 1 == 0,
            "milestones must be a dense array")
        assert(type(value) == "number" and value >= 1 and value < 2^53 and value % 1 == 0,
            "milestone entries must be positive exact integers")
        if key > 1 then assert(value > copy[key - 1], "milestones must be strictly increasing") end
        copy[key] = value
        milestone_count = key
    end
    assert(milestone_count == #milestones, "milestones must be a dense array")
    local gamma = number(settings.gamma == nil and 0.1 or settings.gamma, "gamma")
    assert(gamma <= 1, "gamma must be <= 1")
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        local reductions = 0
        for _, milestone in ipairs(copy) do
            if step >= milestone then reductions = reductions + 1 else break end
        end
        return initial * gamma ^ reductions
    end
end

function schedules.warmup_multistep(settings)
    options(settings, { initial_lr = true, peak_lr = true, warmup_steps = true,
        milestones = true, gamma = true })
    local initial = number(settings.initial_lr == nil and 0 or settings.initial_lr, "initial_lr")
    local peak = number(settings.peak_lr, "peak_lr")
    local warmup = count(settings.warmup_steps, "warmup_steps", 0)
    assert(initial <= peak, "initial_lr must be <= peak_lr")
    local milestones = settings.milestones
    assert(type(milestones) == "table", "milestones must be a dense array of positive integers")
    local copy, milestone_count = {}, 0
    for key, value in pairs(milestones) do
        assert(type(key) == "number" and key >= 1 and key <= #milestones and key % 1 == 0,
            "milestones must be a dense array")
        assert(type(value) == "number" and value >= 1 and value < 2^53 and value % 1 == 0,
            "milestone entries must be positive exact integers")
        if key > 1 then assert(value > copy[key - 1], "milestones must be strictly increasing") end
        copy[key], milestone_count = value, key
    end
    assert(milestone_count == #milestones, "milestones must be a dense array")
    local gamma = number(settings.gamma == nil and 0.1 or settings.gamma, "gamma")
    assert(gamma <= 1, "gamma must be <= 1")
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        if step < warmup then return initial + (peak - initial) * (step / warmup) end
        local offset = step - warmup
        local reductions = 0
        for _, milestone in ipairs(copy) do
            if offset >= milestone then reductions = reductions + 1 else break end
        end
        return peak * gamma ^ reductions
    end
end

function schedules.one_cycle(settings)
    options(settings, { max_lr = true, total_steps = true, pct_start = true, initial_lr = true, final_lr = true })
    local peak = number(settings.max_lr, "max_lr")
    local total = count(settings.total_steps, "total_steps", 1)
    local pct = settings.pct_start == nil and 0.3 or settings.pct_start
    assert(type(pct) == "number" and pct > 0 and pct < 1, "pct_start must be in (0, 1)")
    local initial = number(settings.initial_lr == nil and peak / 25 or settings.initial_lr, "initial_lr")
    local finish = number(settings.final_lr == nil and initial / 1e4 or settings.final_lr, "final_lr")
    assert(initial <= peak and finish <= peak, "initial_lr and final_lr must be <= max_lr")
    local warmup = math.max(1, math.floor(total * pct))
    assert(warmup < total, "pct_start must leave at least one decay step")
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        if step >= total then return finish end
        if step < warmup then return initial + (peak - initial) * (step / warmup) end
        return peak + (finish - peak) * ((step - warmup) / (total - warmup))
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

function schedules.warmup_stable_decay(settings)
    options(settings, { initial_lr = true, peak_lr = true, min_lr = true,
        warmup_steps = true, stable_steps = true, decay_steps = true, decay = true })
    local initial = number(settings.initial_lr == nil and 0 or settings.initial_lr, "initial_lr")
    local peak = number(settings.peak_lr, "peak_lr")
    local minimum = number(settings.min_lr == nil and 0 or settings.min_lr, "min_lr")
    local warmup = count(settings.warmup_steps, "warmup_steps", 0)
    local stable = count(settings.stable_steps, "stable_steps", 0)
    local decay_steps = count(settings.decay_steps, "decay_steps", 1)
    local decay = settings.decay == nil and "linear" or settings.decay
    assert(decay == "linear" or decay == "cosine" or decay == "sqrt",
        "decay must be 'linear', 'cosine', or 'sqrt'")
    assert(initial <= peak and minimum <= peak, "initial_lr and min_lr must be <= peak_lr")
    local stable_end = warmup + stable
    return function(completed_updates)
        local step = count(completed_updates, "completed_updates", 0)
        if step < warmup then return initial + (peak - initial) * (step / warmup) end
        if step < stable_end then return peak end
        local offset = step - stable_end
        if offset >= decay_steps then return minimum end
        local progress = offset / decay_steps
        if decay == "cosine" then
            return minimum + (peak - minimum) * 0.5 * (1 + math.cos(math.pi * progress))
        end
        if decay == "sqrt" then
            return minimum + (peak - minimum) * (1 - math.sqrt(progress))
        end
        return peak + (minimum - peak) * progress
    end
end

return schedules
