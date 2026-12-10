local ffi = require("ffi")
local sm = require("snowmoon")

ffi.cdef[[int getpid(void);]]
local checkpoint = {}
local header = "SNOWMOON ASR CONV CTC V1\n"

function checkpoint.save(path, parameters)
    local temporary = ("%s.%d.partial"):format(path, ffi.C.getpid())
    local file = assert(io.open(temporary, "wb"))
    assert(file:write(header))
    sm.no_grad(function()
        for _, parameter in ipairs(parameters) do
            local flat = parameter:to("cpu"):reshape({ parameter:numel() })
            assert(file:write(flat:numel(), "\n"))
            for index = 1, flat:numel() do assert(file:write(("%.9g\n"):format(flat:get(index)))) end
        end
    end)
    assert(file:close())
    assert(os.rename(temporary, path))
end

function checkpoint.load(path, parameters)
    local file = assert(io.open(path, "rb"))
    assert(file:read(#header) == header, "invalid speech checkpoint")
    local weights = {}
    for index, parameter in ipairs(parameters) do
        assert(tonumber(file:read("*l")) == parameter:numel(), "speech checkpoint shape mismatch")
        local values = {}
        for i = 1, parameter:numel() do
            local value = tonumber(file:read("*l"))
            assert(value and value == value and math.abs(value) < math.huge, "invalid speech checkpoint weight")
            values[i] = value
        end
        weights[index] = sm.tensor(values, nil, { device = parameter:device() })
    end
    assert(file:read(1) == nil and file:close(), "unexpected data in speech checkpoint")
    sm.no_grad(function()
        for index, parameter in ipairs(parameters) do
            parameter:reshape({ parameter:numel() }):mul_(0):add_(weights[index])
        end
    end)
end

return checkpoint
