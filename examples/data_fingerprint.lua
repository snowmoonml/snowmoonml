local identify = require("snowmoon.data.fingerprint")

return function(content)
    return identify(function()
        local chunk = content
        content = nil
        return chunk
    end)
end
