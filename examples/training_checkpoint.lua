local ffi = require("ffi")
local sm = require("snowmoon")
local tensor_state = require("snowmoon.core.tensor")

ffi.cdef[[int getpid(void);]]
local checkpoint = {}
local header = "SNOWMOON TRAINING CHECKPOINT V1"
local nonce = 0

local function line(file)
    local value = assert(file:read("*l"), "truncated checkpoint")
    return value
end

local function integer(value, label)
    assert(value and value >= 0 and value < 2^53 and value % 1 == 0, "invalid checkpoint " .. label)
    return value
end

local function finite(value)
    return value and value == value and math.abs(value) < math.huge
end

local function signature(tensor)
    return tensor:dtype() .. " " .. table.concat(tensor:shape(), ",")
end

local function write_tensor(file, tensor)
    assert(file:write(signature(tensor), "\n"))
    local flat = tensor:to("cpu"):reshape({ tensor:numel() })
    for i = 1, flat:numel() do
        local value = flat:get(i)
        assert(finite(value), "checkpoint contains a non-finite tensor value")
        assert(file:write(("%.9g\n"):format(value)))
    end
end

local function read_tensor(file, target, device)
    assert(line(file) == signature(target), "checkpoint shape mismatch or wrong dtype")
    local values = {}
    for i = 1, target:numel() do
        local value = tonumber(line(file))
        assert(finite(value) and finite(tonumber(ffi.cast("float", value))), "invalid checkpoint tensor value")
        values[i] = value
    end
    return sm.tensor(values, target:shape(), { device = device, dtype = target:dtype() })
end

local function write_optimizer(file, data)
    assert(file:write(data.kind, "\n", #data.states, "\n"))
    local keys = {}
    for name in pairs(data.settings) do keys[#keys + 1] = name end
    table.sort(keys)
    assert(file:write(#keys, "\n"))
    for _, key in ipairs(keys) do assert(file:write(("%s %.17g\n"):format(key, data.settings[key]))) end
    for _, state in ipairs(data.states) do
        assert(file:write(state and state.step or 0, "\n"))
        if state then
            write_tensor(file, state.first)
            write_tensor(file, state.second)
        end
    end
end

local function read_optimizer(file, kind, parameters, optimizer)
    assert(kind == "SGD" or kind == "AdamW", "invalid checkpoint optimizer kind")
    local count = integer(tonumber(line(file)), "optimizer parameter count")
    assert(count == #parameters, "optimizer parameter count mismatch")
    local data = { kind = kind, settings = {}, states = {} }
    for _ = 1, integer(tonumber(line(file)), "settings count") do
        local key, raw = line(file):match("^(%w[%w_]*) (%S+)$")
        local value = tonumber(raw)
        assert(key and finite(value) and data.settings[key] == nil, "invalid checkpoint optimizer setting")
        data.settings[key] = value
    end
    for index = 1, count do
        local step = integer(tonumber(line(file)), "optimizer update count")
        if step == 0 then
            data.states[index] = false
        else
            assert(kind == "AdamW", "unexpected moments for stateless optimizer")
            local parameter = parameters[index]
            local device = optimizer and parameter:device() or "cpu"
            data.states[index] = { step = step, first = read_tensor(file, parameter, device),
                second = read_tensor(file, parameter, device) }
        end
    end
    return data
end

local function check_parameters(optimizer, parameters)
    if not optimizer then return end
    local actual = optimizer:parameters()
    assert(#actual == #parameters, "optimizer parameter count mismatch")
    for index, parameter in ipairs(actual) do
        assert(parameter == parameters[index], "optimizer checkpoint parameter order mismatch")
    end
end

function checkpoint.with_file(path, mode, operation)
    local file = assert(io.open(path, mode))
    local ok, result = pcall(operation, file)
    local closed, problem = file:close()
    if not ok then error(result, 0) end
    assert(closed, problem)
    return result
end

function checkpoint.save(path, parameters, optimizer, step)
    check_parameters(optimizer, parameters)
    step = integer(step or 0, "step")
    nonce = nonce + 1
    local temporary = ("%s.%d.%d.partial"):format(path, ffi.C.getpid(), nonce)
    local ok, problem = pcall(function()
        checkpoint.with_file(temporary, "wb", function(file)
            assert(file:write(header, "\n", step, "\n", #parameters, "\n"))
            sm.no_grad(function()
                for _, parameter in ipairs(parameters) do write_tensor(file, parameter) end
                if optimizer then
                    write_optimizer(file, optimizer:state_dict())
                else
                    assert(file:write("weights\n"))
                end
            end)
        end)
        assert(os.rename(temporary, path))
    end)
    if not ok then
        os.remove(temporary)
        error(problem, 0)
    end
end

function checkpoint.load(path, parameters, optimizer)
    check_parameters(optimizer, parameters)
    for _, parameter in ipairs(parameters) do
        tensor_state.assert_writable(assert(tensor_state.state(parameter), "checkpoint destination must be a tensor"))
    end
    return sm.no_grad(function()
        local pack = checkpoint.with_file(path, "rb", function(file)
            assert(line(file) == header, "invalid training checkpoint")
            local step = integer(tonumber(line(file)), "step")
            assert(tonumber(line(file)) == #parameters, "checkpoint parameter count mismatch")
            local weights = {}
            for index, parameter in ipairs(parameters) do weights[index] = read_tensor(file, parameter, parameter:device()) end
            local kind = line(file)
            local state = kind ~= "weights" and read_optimizer(file, kind, parameters, optimizer) or nil
            assert(file:read(1) == nil, "unexpected data in checkpoint")
            return { step = step, weights = weights, state = state }
        end)
        if optimizer then optimizer:load_state_dict(assert(pack.state, "checkpoint has no optimizer state")) end
        for index, parameter in ipairs(parameters) do parameter:copy_(pack.weights[index]) end
        return pack.step
    end)
end

return checkpoint
