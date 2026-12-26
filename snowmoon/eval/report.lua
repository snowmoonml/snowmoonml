-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")

local report = {}

local function validate(value)
    assert(type(value) == "table" and value.schema == "snowmoon.eval.v1",
        "expected a snowmoon.eval.v1 report")
    assert(type(value.task) == "table", "eval report task metadata is missing")
    if value.split_fingerprint ~= nil then
        assert(type(value.split_fingerprint) == "string" and value.split_fingerprint ~= "",
            "eval report split_fingerprint must be a nonempty string")
    end
    assert(type(value.metrics) == "table" and #value.metrics > 0,
        "eval report metrics must be non-empty")
    return value
end

function report.encode(value)
    return json.encode(validate(value))
end

function report.decode(source)
    assert(type(source) == "string", "eval report source must be a JSON string")
    return validate(json.decode(source))
end

return report
