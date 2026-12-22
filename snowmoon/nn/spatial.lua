-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local spatial = {}

function spatial.integer(value, minimum)
    return type(value) == "number" and value >= minimum and value < 2^51 and value % 1 == 0
end

function spatial.pair(value, minimum, label)
    local height, width = value, value
    if type(value) == "table" then
        for key in pairs(value) do assert(key == 1 or key == 2, label .. " expects a pair") end
        height, width = value[1], value[2]
    end
    assert(spatial.integer(height, minimum) and spatial.integer(width, minimum), "invalid " .. label)
    return height, width
end

function spatial.triple(value, minimum, label)
    local depth, height, width = value, value, value
    if type(value) == "table" then
        for key in pairs(value) do assert(key == 1 or key == 2 or key == 3, label .. " expects a triple") end
        depth, height, width = value[1], value[2], value[3]
    end
    assert(spatial.integer(depth, minimum) and spatial.integer(height, minimum) and spatial.integer(width, minimum),
        "invalid " .. label)
    return { depth, height, width }
end

return spatial
