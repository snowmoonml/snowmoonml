local sm = require("snowmoon")
local check = require("tests.check")

local function compare_with_cpu(width)
    local values, seed = {}, {}
    for i = 1, 3 * width do values[i] = ((i * 17) % 29 - 14) / 8 end
    for i = 1, 2 * width do seed[i] = ((i * 11) % 19 - 9) / 4 end

    local function run(device)
        local layer = sm.nn.LayerNorm(width, 1e-3, device)
        sm.no_grad(function()
            layer.weight:mul_(1.5)
            layer.bias:add_(0.25)
        end)
        local input = sm.tensor(values, { 3, width }, { device = device }):slice(1, 2, 3):requires_grad_()
        local output = layer(input)
        output:backward(sm.tensor(seed, { width, 2 }, { device = device }):transpose(1, 2))
        return { output:to("cpu"), input.grad:to("cpu"), layer.weight.grad:to("cpu"), layer.bias.grad:to("cpu") }
    end

    local cpu, cuda = run("cpu"), run("cuda")
    for i, expected in ipairs(cpu) do
        assert((cuda[i] - expected):abs():max():get() <= 3e-6,
            ("LayerNorm width %d CPU/CUDA mismatch in output or gradient %d"):format(width, i))
    end
end

return function(device)
    local norm = sm.nn.LayerNorm(2, 1e-5, device)
    local input = sm.tensor({ 1, 3, 2, 2 }, { 2, 2 }, { device = device })
    local expected = 1 / math.sqrt(1 + 1e-5)
    local output = norm(input)
    check.tensor(output:to("cpu"), { 2, 2 }, { -expected, expected, 0, 0 }, 1e-6)
    output:sum():backward()
    check.tensor(norm.weight.grad:to("cpu"), { 2 }, { -expected, expected }, 1e-6)
    check.tensor(norm.bias.grad:to("cpu"), { 2 }, { 2, 2 })
    check.gradient(function(x) return norm(x) end,
        { sm.tensor({ -1, 2, 0.5, 0.8 }, { 2, 2 }, { device = device }) })
    check.fails("width on the last axis", function() norm(sm.tensor({ 1 }, nil, { device = device })) end)

    local contiguous = sm.tensor({ 1, 3, 4, 0, 2, 4, -3, 1 }, { 2, 2, 2 }, { device = device })
    local strided = sm.tensor({ 1, 3, 2, 4, 4, 0, -3, 1 }, { 2, 2, 2 }, { device = device }):transpose(1, 2)
    local dense_output, strided_output = norm(contiguous):to("cpu"), norm(strided):to("cpu")
    assert((dense_output - strided_output):abs():max():get() <= 1e-6)
    check.gradient(function(x) return norm(x) end, { contiguous })
    local empty = sm.tensor({}, { 0, 2, 2 }, { device = device })
    check.tensor(norm(empty), { 0, 2, 2 }, {})

    if device == "cuda" then
        for _, width in ipairs({ 1, 33, 128, 129 }) do compare_with_cpu(width) end
        print("PASS CUDA LayerNorm output and gradients, offset rows, and wide-row fallback")
    end
end
