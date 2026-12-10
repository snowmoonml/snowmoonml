local optimizer = require("snowmoon.optim.optimizer")

local function update(_, gradient, _, settings)
    return settings.lr * gradient
end

return function(parameters, options)
    return optimizer.new(parameters, optimizer.options({ lr = 0.01 }, options), update)
end
