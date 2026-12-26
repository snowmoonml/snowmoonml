-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local confusion = require("snowmoon.metrics.confusion")
local replay = require("snowmoon.core.replay")

local agreement = {}
local methods = {}

local option_fields = { num_classes = true, axis = true, ignore_index = true, weights = true }

local function new(options)
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    for name in pairs(options) do
        assert(option_fields[name], "unknown metric option: " .. tostring(name))
    end
    local classes = options.num_classes
    assert(type(classes) == "number" and classes >= 1 and classes < 2^53 and classes % 1 == 0,
        "num_classes must be a positive exact integer")
    local weights = options.weights
    if weights == nil then weights = "none" end
    assert(weights == "none" or weights == "linear" or weights == "quadratic",
        "cohen_kappa weights must be none, linear, or quadratic")
    local base = confusion.confusion_matrix({
        num_classes = classes, axis = options.axis, ignore_index = options.ignore_index, normalize = "none",
    })
    return setmetatable({ _matrix = base, _classes = classes, _weights = weights }, { __index = methods })
end

function methods:update(predictions, targets, options)
    capture.require_eager("updating a metric")
    replay.reject("updating a metric")
    self._matrix:update(predictions, targets, options)
    return self
end

function methods:compute()
    local matrix = self._matrix:compute()
    local classes = self._classes
    local rows, columns = {}, {}
    local diagonal, total = 0, 0
    for row = 1, classes do
        rows[row], columns[row] = 0, 0
    end
    for row = 1, classes do
        for column = 1, classes do
            local count = matrix[row][column]
            rows[row] = rows[row] + count
            columns[column] = columns[column] + count
            total = total + count
            if row == column then diagonal = diagonal + count end
        end
    end
    if total == 0 then return 0 end
    local observed, expected = 0, 0
    for row = 1, classes do
        for column = 1, classes do
            local weight
            if self._weights == "none" then
                weight = row == column and 0 or 1
            elseif self._weights == "linear" then
                weight = math.abs(row - column) / (classes - 1)
            else
                local difference = (row - column) / (classes - 1)
                weight = difference * difference
            end
            if weight ~= 0 then
                observed = observed + weight * matrix[row][column]
                expected = expected + weight * rows[row] * columns[column] / total
            end
        end
    end
    if expected == 0 then return 1 end
    return 1 - observed / expected
end

function methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    self._matrix:reset()
    return self
end

function agreement.cohen_kappa(options)
    return new(options)
end

return agreement
