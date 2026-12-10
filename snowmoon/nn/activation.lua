local op = require("snowmoon.ops.registry").call
local Module = require("snowmoon.nn.module")

return function()
    return Module(function(_, input)
        return op("where", op("le", input, 0), 0, input)
    end)
end
