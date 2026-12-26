-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

return function(values, shape, device, format)
    return tape.require_grad(tensor.new(values, shape, { device = device, dtype = format or "float32" }), true)
end
