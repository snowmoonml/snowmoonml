-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local joining = require("snowmoon.ops.primitives.concat")

local methods = {}
local allowed_options = {
    lr = true, max_iter = true, max_eval = true, tolerance_grad = true,
    tolerance_change = true, history_size = true, line_search_fn = true, maximize = true,
}

local function finite_nonnegative(value, name)
    assert(type(value) == "number" and value >= 0 and value < math.huge,
        "LBFGS " .. name .. " must be a finite non-negative number")
    return value
end

local function positive_integer(value, name)
    assert(type(value) == "number" and value >= 1 and value < 2^53 and value % 1 == 0,
        "LBFGS " .. name .. " must be a positive exact integer")
    return value
end

local function make_settings(options)
    if options == nil then options = {} end
    assert(type(options) == "table", "LBFGS options must be a table")
    for key in pairs(options) do
        assert(allowed_options[key], "unknown optimizer option: " .. tostring(key))
    end
    local settings = {}
    settings.lr = finite_nonnegative(options.lr == nil and 1 or options.lr, "lr")
    settings.max_iter = positive_integer(options.max_iter == nil and 20 or options.max_iter, "max_iter")
    settings.max_eval = options.max_eval == nil and math.floor(settings.max_iter * 5 / 4)
        or positive_integer(options.max_eval, "max_eval")
    settings.max_eval = positive_integer(settings.max_eval, "max_eval")
    settings.tolerance_grad = finite_nonnegative(options.tolerance_grad == nil and 1e-7
        or options.tolerance_grad, "tolerance_grad")
    settings.tolerance_change = finite_nonnegative(options.tolerance_change == nil and 1e-9
        or options.tolerance_change, "tolerance_change")
    settings.history_size = positive_integer(options.history_size == nil and 100 or options.history_size,
        "history_size")
    local line_search = options.line_search_fn
    if line_search == nil then line_search = false end
    assert(line_search == false or line_search == "strong_wolfe",
        "LBFGS line_search_fn must be nil or 'strong_wolfe'")
    settings.line_search_fn = line_search
    settings.maximize = false
    if options.maximize ~= nil then settings.maximize = options.maximize end
    assert(type(settings.maximize) == "boolean", "LBFGS maximize must be a boolean")
    return settings
end

local function copy_settings(settings)
    return {
        lr = settings.lr, max_iter = settings.max_iter, max_eval = settings.max_eval,
        tolerance_grad = settings.tolerance_grad, tolerance_change = settings.tolerance_change,
        history_size = settings.history_size, line_search_fn = settings.line_search_fn,
        maximize = settings.maximize,
    }
end

local function check_settings(expected, actual)
    assert(type(actual) == "table", "missing optimizer settings")
    for name, value in pairs(expected) do
        assert(actual[name] == value, "optimizer setting mismatch: " .. name)
    end
    for name in pairs(actual) do
        assert(expected[name] ~= nil, "unknown optimizer setting: " .. tostring(name))
    end
end

local function validate_parameters(parameters)
    assert(type(parameters) == "table", "LBFGS expects a dense parameter array")
    if parameters[1] ~= nil and type(parameters[1]) == "table" and not tensor.state(parameters[1])
        and rawget(parameters[1], "params") ~= nil then
        error("LBFGS does not support parameter groups", 2)
    end
    local graph = tape.graph()
    local seen, storage, result = {}, {}, {}
    local length, count = #parameters, 0
    local first_dtype, first_device, total = nil, nil, 0
    for key, value in pairs(parameters) do
        assert(type(key) == "number" and key >= 1 and key <= length and key % 1 == 0
            and tensor.state(value), "LBFGS expects a dense parameter array")
        count = count + 1
    end
    assert(count == length, "LBFGS expects a dense parameter array")
    for index, value in ipairs(parameters) do
        local state = tensor.state(value)
        assert(state and not tape.node(graph, value), "optimizer parameters must be leaf tensors")
        local format = state.buffer.dtype
        assert(format == "float32" or format == "float64", "optimizer parameters must be float32 or float64")
        if first_dtype == nil then
            first_dtype, first_device = format, state.buffer.device
        else
            assert(format == first_dtype and state.buffer.device == first_device,
                "LBFGS parameters must share a device and dtype")
        end
        assert(not seen[value], "LBFGS parameter appears more than once")
        assert(not storage[state.buffer], "LBFGS parameters must not share storage")
        seen[value], storage[state.buffer] = true, true
        total = total + state.count
        assert(total < 2^53, "LBFGS parameters exceed the exact integer range")
        result[index] = value
    end
    return result, total, first_dtype, first_device
end

local function check_gradient(parameter, gradient)
    local target = tensor.state(parameter)
    local source = assert(tensor.state(gradient), "optimizer gradient must be a tensor")
    assert(layout.same_shape(target.shape, source.shape), "optimizer gradient shape must match parameter")
    assert(target.buffer.device == source.buffer.device and target.buffer.dtype == source.buffer.dtype,
        "optimizer gradient device and dtype must match parameter")
    return gradient
end

local function gather_gradients(self)
    return tape.no_grad(function()
        local parts = {}
        for index, parameter in ipairs(self._parameters) do
            local gradient = rawget(parameter, "grad")
            if gradient == nil then gradient = parameter:detach() * 0
            else gradient = check_gradient(parameter, gradient) end
            parts[index] = gradient:flatten()
        end
        local flat = #parts == 1 and parts[1] or joining.concat(parts, 1)
        if self._settings.maximize then flat = -flat end
        return flat
    end)
end

local function scalar_value(value)
    local state = tensor.state(value)
    if state then
        assert(state.count == 1, "LBFGS closure must return a scalar tensor or number")
        return value:item()
    end
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        "LBFGS closure must return a finite scalar tensor or number")
    return value
end

local function evaluate(self, closure)
    self:zero_grad()
    local result = closure()
    local value = scalar_value(result)
    local gradient = gather_gradients(self)
    return result, value, gradient
end

local function clone_parameters(self)
    return tape.no_grad(function()
        local copies = {}
        for index, parameter in ipairs(self._parameters) do copies[index] = parameter:detach():clone() end
        return copies
    end)
end

local function restore_parameters(self, copies)
    tape.no_grad(function()
        for index, parameter in ipairs(self._parameters) do parameter:copy_(copies[index]) end
    end)
end

local function add_scaled_parameters(self, step_size, vector)
    tape.no_grad(function()
        local offset = 0
        for _, parameter in ipairs(self._parameters) do
            local count = parameter:numel()
            local segment = vector:slice(1, offset + 1, offset + count):reshape(parameter:shape())
            parameter:add_(segment * step_size)
            offset = offset + count
        end
    end)
end

local function dot(left, right)
    return (left * right):sum():get()
end

local function max_abs(value)
    return value:abs():max():get()
end

local function cubic_interpolate(x1, f1, g1, x2, f2, g2, lower, upper)
    local xmin, xmax
    if lower ~= nil then xmin, xmax = lower, upper
    elseif x1 <= x2 then xmin, xmax = x1, x2
    else xmin, xmax = x2, x1 end
    local d1 = g1 + g2 - 3 * (f1 - f2) / (x1 - x2)
    local d2_square = d1 * d1 - g1 * g2
    if d2_square >= 0 then
        local d2 = math.sqrt(d2_square)
        local minimum
        if x1 <= x2 then
            minimum = x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2 * d2))
        else
            minimum = x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2 * d2))
        end
        return math.min(math.max(minimum, xmin), xmax)
    end
    return (xmin + xmax) / 2
end

local function strong_wolfe(objective, t, direction, f, g, gtd, tolerance_change, max_ls)
    local c1, c2 = 1e-4, 0.9
    local d_norm = max_abs(direction)
    local f_new, g_new = objective(t)
    local ls_func_evals = 1
    local gtd_new = dot(g_new, direction)
    local t_prev, f_prev, g_prev, gtd_prev = 0, f, g, gtd
    local done = false
    local ls_iter = 0
    local bracket, bracket_f, bracket_g, bracket_gtd
    while ls_iter < max_ls do
        if f_new > (f + c1 * t * gtd) or (ls_iter > 1 and f_new >= f_prev) then
            bracket = { t_prev, t }
            bracket_f = { f_prev, f_new }
            bracket_g = { g_prev, g_new }
            bracket_gtd = { gtd_prev, gtd_new }
            break
        end
        if math.abs(gtd_new) <= -c2 * gtd then
            bracket, bracket_f, bracket_g, bracket_gtd = { t }, { f_new }, { g_new }, { gtd_new }
            done = true
            break
        end
        if gtd_new >= 0 then
            bracket = { t_prev, t }
            bracket_f = { f_prev, f_new }
            bracket_g = { g_prev, g_new }
            bracket_gtd = { gtd_prev, gtd_new }
            break
        end
        local min_step = t + 0.01 * (t - t_prev)
        local max_step = t * 10
        local previous = t
        t = cubic_interpolate(t_prev, f_prev, gtd_prev, t, f_new, gtd_new, min_step, max_step)
        t_prev, f_prev, g_prev, gtd_prev = previous, f_new, g_new, gtd_new
        f_new, g_new = objective(t)
        ls_func_evals = ls_func_evals + 1
        gtd_new = dot(g_new, direction)
        ls_iter = ls_iter + 1
    end
    if ls_iter == max_ls then
        bracket = { 0, t }
        bracket_f = { f, f_new }
        bracket_g = { g, g_new }
        bracket_gtd = { gtd, gtd_new }
    end
    local insufficient = false
    local low_pos, high_pos
    if bracket_f[1] <= bracket_f[#bracket_f] then low_pos, high_pos = 1, #bracket_f
    else low_pos, high_pos = #bracket_f, 1 end
    while not done and ls_iter < max_ls do
        if math.abs(bracket[2] - bracket[1]) * d_norm < tolerance_change then break end
        t = cubic_interpolate(bracket[1], bracket_f[1], bracket_gtd[1], bracket[2], bracket_f[2], bracket_gtd[2])
        local low = math.min(bracket[1], bracket[2])
        local high = math.max(bracket[1], bracket[2])
        local eps = 0.1 * (high - low)
        if math.min(high - t, t - low) < eps then
            if insufficient or t >= high or t <= low then
                if math.abs(t - high) < math.abs(t - low) then t = high - eps else t = low + eps end
                insufficient = false
            else
                insufficient = true
            end
        else
            insufficient = false
        end
        f_new, g_new = objective(t)
        ls_func_evals = ls_func_evals + 1
        gtd_new = dot(g_new, direction)
        ls_iter = ls_iter + 1
        if f_new > (f + c1 * t * gtd) or f_new >= bracket_f[low_pos] then
            bracket[high_pos], bracket_f[high_pos] = t, f_new
            bracket_g[high_pos], bracket_gtd[high_pos] = g_new, gtd_new
            if bracket_f[1] <= bracket_f[2] then low_pos, high_pos = 1, 2 else low_pos, high_pos = 2, 1 end
        else
            if math.abs(gtd_new) <= -c2 * gtd then done = true
            elseif gtd_new * (bracket[high_pos] - bracket[low_pos]) >= 0 then
                bracket[high_pos], bracket_f[high_pos] = bracket[low_pos], bracket_f[low_pos]
                bracket_g[high_pos], bracket_gtd[high_pos] = bracket_g[low_pos], bracket_gtd[low_pos]
            end
            bracket[low_pos], bracket_f[low_pos] = t, f_new
            bracket_g[low_pos], bracket_gtd[low_pos] = g_new, gtd_new
        end
    end
    return bracket_f[low_pos], bracket_g[low_pos], bracket[low_pos], ls_func_evals
end

local function copy_flat(value, numel, format, target_device)
    local state = assert(tensor.state(value), "LBFGS state tensor must be a tensor")
    assert(state.buffer.dtype == format and state.count == numel and #state.shape == 1,
        "LBFGS state tensor must match the flattened parameter size and dtype")
    return value:to(target_device):detach():clone()
end

local function copy_state(self)
    local state = self._state
    if next(state) == nil then return false end
    assert(state.func_evals ~= nil and state.n_iter ~= nil, "invalid LBFGS state")
    local result = { func_evals = state.func_evals, n_iter = state.n_iter }
    local parameter = self._parameters[1]
    local numel = self._numel
    local format = tensor.state(parameter).buffer.dtype
    local device = tensor.state(parameter).buffer.device
    if state.d ~= nil then result.d = copy_flat(state.d, numel, format, device) end
    if state.t ~= nil then result.t = state.t end
    if state.old_dirs ~= nil then
        result.old_dirs, result.old_stps, result.ro = {}, {}, {}
        for index, value in ipairs(state.old_dirs) do
            result.old_dirs[index] = copy_flat(value, numel, format, device)
        end
        for index, value in ipairs(state.old_stps) do
            result.old_stps[index] = copy_flat(value, numel, format, device)
        end
        for index, value in ipairs(state.ro) do result.ro[index] = value end
    end
    if state.H_diag ~= nil then result.H_diag = state.H_diag end
    if state.prev_flat_grad ~= nil then result.prev_flat_grad = copy_flat(state.prev_flat_grad, numel, format, device) end
    if state.prev_loss ~= nil then result.prev_loss = state.prev_loss end
    return result
end

local function validate_number(value, name)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        "invalid LBFGS state " .. name)
    return value
end

local function restore_state(self, saved)
    if saved == false or saved == nil then return {} end
    assert(type(saved) == "table", "invalid LBFGS state")
    for key in pairs(saved) do
        assert(key == "func_evals" or key == "n_iter" or key == "d" or key == "t" or key == "old_dirs"
            or key == "old_stps" or key == "ro" or key == "H_diag" or key == "prev_flat_grad"
            or key == "prev_loss", "unexpected optimizer state field: " .. tostring(key))
    end
    for _, key in ipairs({ "func_evals", "n_iter" }) do
        local value = saved[key]
        assert(type(value) == "number" and value >= 0 and value < 2^53 and value % 1 == 0,
            "invalid LBFGS state " .. key)
    end
    local parameter = self._parameters[1]
    local numel = self._numel
    local format = tensor.state(parameter).buffer.dtype
    local device = tensor.state(parameter).buffer.device
    local result = { func_evals = saved.func_evals, n_iter = saved.n_iter }
    if saved.d ~= nil then result.d = copy_flat(saved.d, numel, format, device) end
    if saved.t ~= nil then result.t = validate_number(saved.t, "t") end
    if saved.old_dirs ~= nil then
        assert(type(saved.old_dirs) == "table" and type(saved.old_stps) == "table" and type(saved.ro) == "table",
            "invalid LBFGS state history")
        assert(#saved.old_dirs == #saved.old_stps and #saved.old_dirs == #saved.ro,
            "invalid LBFGS state history")
        assert(#saved.old_dirs <= self._settings.history_size, "invalid LBFGS state history size")
        local history = {}
        for index, value in ipairs(saved.ro) do history[index] = validate_number(value, "ro") end
        result.ro = history
        result.old_dirs, result.old_stps = {}, {}
        for index, value in ipairs(saved.old_dirs) do
            result.old_dirs[index] = copy_flat(value, numel, format, device)
        end
        for index, value in ipairs(saved.old_stps) do
            result.old_stps[index] = copy_flat(value, numel, format, device)
        end
    end
    if saved.H_diag ~= nil then result.H_diag = validate_number(saved.H_diag, "H_diag") end
    if saved.prev_flat_grad ~= nil then result.prev_flat_grad = copy_flat(saved.prev_flat_grad, numel, format, device) end
    if saved.prev_loss ~= nil then result.prev_loss = validate_number(saved.prev_loss, "prev_loss") end
    return result
end

local function array_size(values, label)
    assert(type(values) == "table", label)
    local count, length = 0, #values
    for index in next, values do
        assert(type(index) == "number" and index >= 1 and index <= length and index % 1 == 0, label)
        count = count + 1
    end
    assert(count == length, label)
    return length
end

function methods:zero_grad()
    capture.require_eager("clearing gradients")
    replay.reject("clearing gradients")
    for _, parameter in ipairs(self._parameters) do rawset(parameter, "grad", nil) end
end

function methods:parameters()
    return layout.copy(self._parameters)
end

function methods:state_dict()
    return tape.no_grad(function()
        local states = {}
        for index = 1, #self._parameters do states[index] = false end
        if #self._parameters > 0 then states[1] = copy_state(self) end
        return { kind = "LBFGS", settings = copy_settings(self._settings), states = states }
    end)
end

function methods:prepare_load_state_dict(data)
    capture.require_eager("loading optimizer state")
    replay.reject("loading optimizer state")
    assert(type(data) == "table" and data.kind == "LBFGS", "optimizer kind mismatch")
    check_settings(self._settings, data.settings)
    assert(type(data.states) == "table", "missing optimizer state")
    assert(array_size(data.states, "optimizer parameter count mismatch") == #self._parameters,
        "optimizer parameter count mismatch")
    local saved = data.states[1]
    for index = 2, #self._parameters do
        assert(data.states[index] == false, "invalid LBFGS state")
    end
    if #self._parameters == 0 then assert(saved == nil or saved == false, "invalid LBFGS state") end
    local restored = restore_state(self, saved)
    return function() self._state = restored end
end

function methods:load_state_dict(data)
    self:prepare_load_state_dict(data)()
end

function methods:step(closure)
    capture.require_eager("LBFGS.step")
    replay.reject("LBFGS.step")
    assert(type(closure) == "function", "LBFGS.step expects a closure")
    if #self._parameters == 0 then return closure() end

    local settings = self._settings
    local state = self._state
    state.func_evals = state.func_evals or 0
    state.n_iter = state.n_iter or 0

    local orig_result, raw_loss, flat_grad = evaluate(self, closure)
    state.func_evals = state.func_evals + 1
    local current_evals = 1
    local loss = settings.maximize and -raw_loss or raw_loss
    if max_abs(flat_grad) <= settings.tolerance_grad then return orig_result end

    local d, t, old_dirs, old_stps, ro, H_diag = state.d, state.t, nil, nil, nil, nil
    if state.old_dirs then
        old_dirs, old_stps, ro = {}, {}, {}
        for index, value in ipairs(state.old_dirs) do old_dirs[index] = value end
        for index, value in ipairs(state.old_stps) do old_stps[index] = value end
        for index, value in ipairs(state.ro) do ro[index] = value end
    end
    H_diag = state.H_diag
    local prev_flat_grad, prev_loss = state.prev_flat_grad, state.prev_loss
    local n_iter = 0

    local function directional(t_value, snapshot)
        add_scaled_parameters(self, t_value, d)
        local ok, result, value, gradient = pcall(evaluate, self, closure)
        restore_parameters(self, snapshot)
        if not ok then error(result, 0) end
        local effective = settings.maximize and -value or value
        return effective, gradient
    end

    while n_iter < settings.max_iter do
        n_iter = n_iter + 1
        state.n_iter = state.n_iter + 1
        if state.n_iter == 1 then
            d = -flat_grad
            old_dirs, old_stps, ro = {}, {}, {}
            H_diag = 1
        else
            local y = flat_grad - prev_flat_grad
            local s = d * t
            local ys = dot(y, s)
            if ys > 1e-10 then
                if #old_dirs == settings.history_size then
                    table.remove(old_dirs, 1); table.remove(old_stps, 1); table.remove(ro, 1)
                end
                old_dirs[#old_dirs + 1], old_stps[#old_stps + 1], ro[#ro + 1] = y, s, 1 / ys
                H_diag = ys / dot(y, y)
            end
            local count = #old_dirs
            local al = {}
            local q = -flat_grad
            for index = count, 1, -1 do
                al[index] = dot(old_stps[index], q) * ro[index]
                q = q - al[index] * old_dirs[index]
            end
            local r = q * H_diag
            for index = 1, count do
                local beta = dot(old_dirs[index], r) * ro[index]
                r = r + (al[index] - beta) * old_stps[index]
            end
            d = r
        end

        prev_flat_grad = flat_grad
        prev_loss = loss
        if state.n_iter == 1 then
            t = math.min(1, 1 / (flat_grad:abs():sum():get())) * settings.lr
        else
            t = settings.lr
        end
        local gtd = dot(flat_grad, d)
        if gtd > -settings.tolerance_change then break end
        if current_evals >= settings.max_eval then break end

        local ls_evals = 0
        local opt_cond = false
        if settings.line_search_fn == "strong_wolfe" then
            local snapshot = clone_parameters(self)
            local function objective(step)
                return directional(step, snapshot)
            end
            loss, flat_grad, t, ls_evals = strong_wolfe(objective, t, d, loss, flat_grad, gtd,
                settings.tolerance_change, math.max(0, settings.max_eval - current_evals))
            add_scaled_parameters(self, t, d)
            opt_cond = max_abs(flat_grad) <= settings.tolerance_grad
        else
            local snapshot = clone_parameters(self)
            add_scaled_parameters(self, t, d)
            if n_iter ~= settings.max_iter then
                local ok, result, value, gradient = pcall(evaluate, self, closure)
                if not ok then
                    restore_parameters(self, snapshot)
                    error(result, 0)
                end
                loss = settings.maximize and -value or value
                flat_grad = gradient
                opt_cond = max_abs(flat_grad) <= settings.tolerance_grad
                ls_evals = 1
            end
        end
        current_evals = current_evals + ls_evals
        state.func_evals = state.func_evals + ls_evals

        if n_iter == settings.max_iter then break end
        if current_evals >= settings.max_eval then break end
        if opt_cond then break end
        if max_abs(d) * math.abs(t) <= settings.tolerance_change then break end
        if math.abs(loss - prev_loss) < settings.tolerance_change then break end
    end

    state.d, state.t, state.old_dirs, state.old_stps, state.ro = d, t, old_dirs, old_stps, ro
    state.H_diag, state.prev_flat_grad, state.prev_loss = H_diag, prev_flat_grad, prev_loss
    return orig_result
end

return function(parameters, options)
    local settings = make_settings(options)
    local result, total, format, device = validate_parameters(parameters)
    return setmetatable({
        _kind = "LBFGS", _settings = settings, _parameters = result, _state = {},
        _numel = total, _dtype = format, _device = device,
    }, { __index = methods })
end
