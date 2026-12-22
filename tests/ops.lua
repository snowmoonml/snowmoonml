-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

require("snowmoon")
local registry = require("snowmoon.ops.registry")

local names = {}
for name in pairs(registry.export({})) do
    if name:sub(-1) ~= "_" then
        names[#names + 1] = name
    end
end
table.sort(names)
assert(#names > 0, "no CPU primitives found")

local shared_tests = {
    all = "boolean", any = "boolean", isfinite = "boolean", isinf = "boolean", isnan = "boolean",
    log1p = "small_argument", expm1 = "small_argument",
    sigmoid = "sigmoid_softplus", softplus = "sigmoid_softplus",
    argmin = "min",
    squeeze = "flatten",
    unsqueeze = "flatten",
}
for _, name in ipairs(names) do
    require("tests.ops." .. (shared_tests[name] or name) .. "_test")
end
print(("PASS %d primitives, generated in-place variants, and differentiable primitive gradient checks"):format(#names))
