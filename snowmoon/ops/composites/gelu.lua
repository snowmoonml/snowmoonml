local scale = math.sqrt(2 / math.pi)

return function(input)
    local inner = scale * input * (1 + 0.044715 * input * input)
    return 0.5 * input * (1 + inner:tanh())
end
