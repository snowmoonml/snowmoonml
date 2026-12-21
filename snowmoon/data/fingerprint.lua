return function(read)
    local a, b, length = 0, 0, 0
    while true do
        local chunk = read()
        if chunk == nil then break end
        length = length + #chunk
        for i = 1, #chunk do
            local byte = chunk:byte(i)
            a = (a * 257 + byte) % 2147483647
            b = (b * 65599 + byte) % 2147483629
        end
    end
    return ("%d-%d-%d"):format(length, a, b)
end
