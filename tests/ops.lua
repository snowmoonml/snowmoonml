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

local boolean_tests = { all = true, any = true, isfinite = true, isinf = true, isnan = true }
for _, name in ipairs(names) do
    require("tests.ops." .. (boolean_tests[name] and "boolean" or name) .. "_test")
end
print(("PASS %d primitives, generated in-place variants, and differentiable primitive gradient checks"):format(#names))
