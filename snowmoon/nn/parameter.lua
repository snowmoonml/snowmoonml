local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

return function(values, shape, device)
    return tape.require_grad(tensor.new(values, shape, { device = device }), true)
end
