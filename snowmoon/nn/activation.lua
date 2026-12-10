local op = require("snowmoon.ops.registry").call
local Module = require("snowmoon.nn.module")

local function forward(_, input)
    return op("where", op("le", input, 0), 0, input)
end

return function() return Module(forward) end
