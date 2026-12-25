-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local csv = require("snowmoon.data.csv")

return function(path, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "TSV source options must be a table")
    if options.delimiter ~= nil then
        assert(options.delimiter == "\t", "TSV source delimiter must be a tab")
    end
    local settings = {}
    for key, value in pairs(options) do settings[key] = value end
    settings.delimiter = "\t"
    return csv(path, settings)
end
