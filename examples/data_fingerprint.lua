return function(content)
    local a, b = 0, 0
    for i = 1, #content do
        local byte = content:byte(i)
        a = (a * 257 + byte) % 2147483647
        b = (b * 65599 + byte) % 2147483629
    end
    return ("%d-%d-%d"):format(#content, a, b)
end
