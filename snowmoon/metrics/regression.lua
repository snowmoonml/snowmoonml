-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local common = require("snowmoon.metrics.common")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local regression = {}
local methods = {}

local modes = {
    mae = true, mse = true, rmse = true, r2 = true, mape = true,
    explained_variance = true, median = true, msle = true, rmsle = true, max_error = true,
}

local function new(options, mode)
    assert(modes[mode], "unknown regression metric mode")
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    for name in pairs(options) do
        error("unknown regression metric option: " .. tostring(name), 2)
    end
    return setmetatable({
        _mode = mode, _sum_abs = 0, _sum_sq = 0, _sum_error = 0,
        _sum_y = 0, _sum_y2 = 0, _sum_ape = 0, _weight = 0,
        _max_error = 0, _errors = {},
    }, { __index = methods })
end

local function finite_number(value, label)
    local number = tonumber(value)
    assert(number ~= nil and number == number and math.abs(number) < math.huge,
        label .. " must be finite numbers")
    return number
end

function methods:update(predictions, targets, options)
    capture.require_eager("updating a metric")
    replay.reject("updating a metric")
    assert(options == nil or type(options) == "table", "expected metric update options table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "mask" or name == "sample_weight", "unknown metric update option: " .. tostring(name))
    end
    local prediction_state = tensor.state(predictions)
    local target_state = tensor.state(targets)
    assert(prediction_state and target_state, "regression metric expects prediction and target tensors")
    assert(prediction_state.buffer.device == target_state.buffer.device, "metric tensors must share a device")
    local device = common.validate_metric_device(target_state.buffer.device)
    assert(prediction_state.buffer.device == device, "metric tensors must use a supported device")
    assert(layout.same_shape(prediction_state.shape, target_state.shape),
        "regression predictions and targets must have the same shape")
    local mask = common.mask_flags(options.mask, target_state, device)
    local weights = common.sample_weights(options.sample_weight, target_state, device)
    local predicted = predictions:detach():to_table({ flat = true })
    local expected = targets:detach():to_table({ flat = true })
    local count = target_state.count
    local sum_abs, sum_sq, sum_error, sum_y, sum_y2, sum_ape, weight_sum =
        self._sum_abs, self._sum_sq, self._sum_error, self._sum_y, self._sum_y2, self._sum_ape, self._weight
    local max_error = self._max_error
    for index = 1, count do
        local active = mask == nil or mask[index]
        local weight = weights and weights[index] or 1
        if active and weight > 0 then
            local p = finite_number(predicted[index], "regression metric predictions")
            local y = finite_number(expected[index], "regression metric targets")
            local error = p - y
            local abs_error = math.abs(error)
            if self._mode == "mape" then
                assert(y ~= 0, "mean_absolute_percentage_error requires nonzero targets")
                sum_ape = sum_ape + weight * (abs_error / math.abs(y))
            elseif self._mode == "msle" or self._mode == "rmsle" then
                assert(p > -1 and y > -1, "mean squared log error requires predictions and targets > -1")
                local log_error = math.log(1 + p) - math.log(1 + y)
                error = log_error
                abs_error = math.abs(log_error)
            end
            if self._mode == "median" then
                self._errors[#self._errors + 1] = { value = abs_error, weight = weight }
            end
            if self._mode == "max_error" and abs_error > max_error then max_error = abs_error end
            sum_abs = sum_abs + weight * abs_error
            sum_sq = sum_sq + weight * error * error
            sum_error = sum_error + weight * error
            sum_y = sum_y + weight * y
            sum_y2 = sum_y2 + weight * y * y
            weight_sum = weight_sum + weight
        end
    end
    self._sum_abs, self._sum_sq, self._sum_error = sum_abs, sum_sq, sum_error
    self._sum_y, self._sum_y2 = sum_y, sum_y2
    self._sum_ape, self._weight, self._max_error = sum_ape, weight_sum, max_error
    return self
end

function methods:compute()
    if self._weight == 0 then return 0 end
    if self._mode == "mae" then return self._sum_abs / self._weight end
    if self._mode == "mse" then return self._sum_sq / self._weight end
    if self._mode == "rmse" then return math.sqrt(self._sum_sq / self._weight) end
    if self._mode == "mape" then return self._sum_ape / self._weight end
    if self._mode == "median" then
        local errors = {}
        for index, entry in ipairs(self._errors) do errors[index] = entry end
        table.sort(errors, function(left, right) return left.value < right.value end)
        local threshold = self._weight / 2
        local cumulative = 0
        for _, entry in ipairs(errors) do
            cumulative = cumulative + entry.weight
            if cumulative >= threshold then return entry.value end
        end
        return errors[#errors].value
    end
    if self._mode == "max_error" then return self._max_error end
    if self._mode == "msle" then return self._sum_sq / self._weight end
    if self._mode == "rmsle" then return math.sqrt(self._sum_sq / self._weight) end
    local mean = self._sum_y / self._weight
    local sst = self._sum_y2 - 2 * mean * self._sum_y + mean * mean * self._weight
    if sst < 0 and sst > -1e-12 then sst = 0 end
    if self._mode == "explained_variance" then
        local error_mean = self._sum_error / self._weight
        local sse = self._sum_sq - 2 * error_mean * self._sum_error + error_mean * error_mean * self._weight
        if sse < 0 and sse > -1e-12 then sse = 0 end
        if sst == 0 then return sse == 0 and 1 or 0 end
        return 1 - sse / sst
    end
    if sst == 0 then
        return self._sum_sq == 0 and 1 or 0
    end
    return 1 - self._sum_sq / sst
end

function regression.mean_absolute_error(options) return new(options, "mae") end
function regression.mean_squared_error(options) return new(options, "mse") end
function regression.root_mean_squared_error(options) return new(options, "rmse") end
function regression.r2_score(options) return new(options, "r2") end
function regression.mean_absolute_percentage_error(options) return new(options, "mape") end
function regression.explained_variance_score(options) return new(options, "explained_variance") end
function regression.median_absolute_error(options) return new(options, "median") end
function regression.mean_squared_log_error(options) return new(options, "msle") end
function regression.root_mean_squared_log_error(options) return new(options, "rmsle") end
function regression.max_error(options) return new(options, "max_error") end

return regression
