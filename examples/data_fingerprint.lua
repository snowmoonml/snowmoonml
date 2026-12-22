-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local identify = require("snowmoon.data.fingerprint")

return function(content)
    return identify(function()
        local chunk = content
        content = nil
        return chunk
    end)
end
