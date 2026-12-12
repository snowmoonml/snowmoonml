local function read_losses(path)
    local losses = {}
    for line in io.lines(path) do
        local step, loss = line:match("^Validation (%d+) | loss (%S+)")
        local phase = "validation"
        if not step then
            step, loss = line:match("^Step (%d+)/%d+ | train (%S+)")
            phase = "training"
        end
        if step then
            local key = phase .. " " .. step
            local value = tonumber(loss)
            assert(not losses[key] and value and math.abs(value) < math.huge, "invalid loss for " .. key)
            losses[key] = value
        end
    end
    return losses
end

local reference, candidate = read_losses(arg[1]), read_losses(arg[2])
local tolerance = 2e-4
local maximum = 0
for _, key in ipairs({ "validation 0", "training 1", "training 2", "training 3", "training 4", "validation 4" }) do
    assert(reference[key] and candidate[key], "missing loss for " .. key)
    local delta = math.abs(reference[key] - candidate[key])
    print(("%s | LibTorch %.8f | Snowmoon %.8f | absolute delta %.8g"):format(key, reference[key], candidate[key], delta))
    maximum = math.max(delta, maximum)
end
assert(maximum <= tolerance, ("matched loss delta %.8g exceeds %.8g nats"):format(maximum, tolerance))
print(("PASS matched six-layer losses | maximum absolute delta %.8g nats"):format(maximum))
