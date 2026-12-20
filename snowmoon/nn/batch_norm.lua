local Module = require("snowmoon.nn.module")
local binding = require("snowmoon.nn.parameter_binding")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local fields = { affine = true, device = true, epsilon = true, momentum = true }

local function update_statistics(self, mean, variance, count)
    local rate = self._momentum
    local corrected_variance = variance * (count / (count - 1))
    local next_mean = self.running_mean * (1 - rate) + mean * rate
    local next_variance = self.running_var * (1 - rate) + corrected_variance * rate
    self.running_mean:copy_(next_mean)
    self.running_var:copy_(next_variance)
end

local function forward(self, input)
    local training = self:training_mode()
    assert(training ~= nil, "BatchNorm needs a training mode: use model:train(), model:eval(), "
        .. "or pass { training = true } or { training = false } to model:call")

    local state = tensor.state(input)
    local format = state and state.buffer.dtype
    assert(format == "float32" or format == "bfloat16", "BatchNorm input must be a float32 or bfloat16 tensor")
    local shape, width = state.shape, self._width
    assert(#shape >= 2 and shape[#shape] == width, "BatchNorm expects its channels on the last axis of a rank-2 or higher tensor")
    assert(state.buffer.device == self.running_mean:device(), "BatchNorm input and layer must be on the same device")
    local count = state.count / width
    assert(not training or count > 1, "BatchNorm training requires more than one value per channel")

    local x = input
    if format == "bfloat16" then
        x = input:cast("float32")
    elseif not layout.is_contiguous(state) then
        x = input:clone({ memory_format = "contiguous" })
    end
    x = x:reshape({ count, width })

    local mean = training and x:mean(1) or self.running_mean
    local centered = x - mean
    local variance = training and (centered * centered):mean(1) or self.running_var
    local output = centered / (variance + self._epsilon):sqrt()
    if self.weight then output = output * self.weight + self.bias end
    output = output:reshape(shape)
    if format == "bfloat16" then output = output:cast("bfloat16") end

    if training and self._momentum ~= 0 then
        tape.no_grad(update_statistics, self, mean, variance, count)
    end
    return output
end

return function(width, options)
    assert(type(width) == "number" and width >= 1 and width < 2^53 and width % 1 == 0,
        "BatchNorm channels must be a positive integer")
    if options == nil then options = {} end
    binding.options(options, fields, "BatchNorm")
    assert(options.affine == nil or type(options.affine) == "boolean", "BatchNorm affine must be a boolean")
    local epsilon = options.epsilon
    if epsilon == nil then epsilon = 1e-5 end
    assert(type(epsilon) == "number", "BatchNorm epsilon must be positive and finite in float32")
    epsilon = dtype.scalar(epsilon)
    assert(epsilon > 0 and epsilon < math.huge, "BatchNorm epsilon must be positive and finite in float32")
    local momentum = options.momentum
    if momentum == nil then momentum = 0.1 end
    assert(type(momentum) == "number" and momentum >= 0 and momentum <= 1,
        "BatchNorm momentum must be between 0 and 1")

    local layer = Module(forward)
    layer._width, layer._epsilon, layer._momentum = width, epsilon, momentum
    local shape, config = { width }, { device = options.device, dtype = "float32" }
    if options.affine ~= false then
        layer:register_parameter("weight", tape.require_grad(tensor.full(shape, 1, config), true))
        layer:register_parameter("bias", tape.require_grad(tensor.full(shape, 0, config), true))
    end
    return layer:register_buffer("running_mean", tensor.full(shape, 0, config))
        :register_buffer("running_var", tensor.full(shape, 1, config))
end
