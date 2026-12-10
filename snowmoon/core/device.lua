local device = {}

function device.normalize(name)
    if name == nil then
        return "cpu"
    end
    assert(name == "cpu" or name == "cuda", "expected device 'cpu' or 'cuda'")
    return name
end

return device
