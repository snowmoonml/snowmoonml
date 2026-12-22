-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local device = {}

function device.normalize(name)
    if name == nil then
        return "cpu"
    end
    assert(name == "cpu" or name == "cuda" or name == "metal" or name == "rocm",
        "expected device 'cpu', 'cuda', 'metal', or 'rocm'")
    return name
end

return device
