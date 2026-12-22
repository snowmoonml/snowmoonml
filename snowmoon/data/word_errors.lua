-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local function words(text)
    local result = {}
    for word in text:gmatch("%S+") do result[#result + 1] = word end
    return result
end

return function(reference, hypothesis)
    local expected, actual = words(reference), words(hypothesis)
    local previous, current = { [0] = 0 }, {}
    for column = 1, #actual do previous[column] = column end
    for row, word in ipairs(expected) do
        current[0] = row
        for column, candidate in ipairs(actual) do
            local substitution = word == candidate and 0 or 1
            current[column] = math.min(previous[column] + 1, current[column - 1] + 1,
                previous[column - 1] + substitution)
        end
        previous, current = current, previous
    end
    return previous[#actual], #expected
end
