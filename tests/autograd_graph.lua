local sm = require("snowmoon")
local check = require("tests.check")
local random = require("snowmoon.core.random")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "expected cpu or cuda")

local left_shape, right_shape, output_shape = { 3, 4 }, { 1, 3 }, { 2, 3 }
local weights = { 0.25, -0.5, 0.75, -1, 0.625, 0.125 }
local upstream = sm.tensor(weights, output_shape, { device = device })
local operations = { "add", "sub", "mul", "tanh" }

local function scalar_graph(graph, left, right)
    local values = { left, right }
    for _, node in ipairs(graph) do
        local name, a, b = node[1], values[node[2]], values[node[3]]
        local value
        if name == "add" then value = a + b
        elseif name == "sub" then value = a - b
        elseif name == "mul" then value = a * b
        else value = math.tanh(a) end
        values[#values + 1] = value
    end
    return values[#values] * values[3] + left + right
end

local function run(seed)
    local draw = random(seed)
    local function integer(high) return 1 + math.floor(draw() * high) end
    local function samples(count)
        local values = {}
        for index = 1, count do values[index] = (integer(9) - 5) / 16 end
        return values
    end
    local left_values, right_values = samples(12), samples(3)
    local graph = { { "mul", 1, 2 } }
    for index = 4, 9 do
        graph[#graph + 1] = { operations[integer(#operations)], index - 1, integer(index - 1) }
    end

    local function objective(left, right)
        local values = { left:slice(2, 2, 4, 2):transpose(1, 2), right:expand(output_shape) }
        for _, node in ipairs(graph) do
            local name, a, b = node[1], values[node[2]], values[node[3]]
            values[#values + 1] = name == "tanh" and a:tanh() or sm[name](a, b)
        end
        return values[#values] * values[3] + values[1] + values[2]
    end

    local function reference()
        local result = {}
        for row = 1, 2 do
            for column = 1, 3 do
                result[#result + 1] = scalar_graph(graph, left_values[(column - 1) * 4 + row * 2], right_values[column])
            end
        end
        return result
    end

    local function reference_loss()
        local loss = 0
        for index, value in ipairs(reference()) do loss = loss + weights[index] * value end
        return loss
    end

    local function finite_difference(values)
        local step, gradients = 1e-5, {}
        for index, value in ipairs(values) do
            values[index] = value + step
            local upper = reference_loss()
            values[index] = value - step
            gradients[index] = (upper - reference_loss()) / (2 * step)
            values[index] = value
        end
        return gradients
    end

    local left = sm.tensor(left_values, left_shape, { device = device, requires_grad = true })
    local right = sm.tensor(right_values, right_shape, { device = device, requires_grad = true })
    local expected_left, expected_right = finite_difference(left_values), finite_difference(right_values)
    local tolerance = 2e-6
    local output = objective(left, right)
    check.tensor(output:to("cpu"), output_shape, reference(), tolerance)
    output:backward(upstream)
    check.tensor(left.grad:to("cpu"), left_shape, expected_left, tolerance)
    check.tensor(right.grad:to("cpu"), right_shape, expected_right, tolerance)

    local grad_left, grad_right = sm.grad(function(a, b) return (objective(a, b) * upstream):sum() end)(left, right)
    check.tensor(grad_left:to("cpu"), left_shape, expected_left, tolerance)
    check.tensor(grad_right:to("cpu"), right_shape, expected_right, tolerance)
end

local count, start = tonumber(arg[2] or "64"), tonumber(arg[3] or "9137")
assert(count and count > 0 and count % 1 == 0 and start and start % 1 == 0, "expected a case count and seed")
for seed = start, start + count - 1 do
    local ok, problem = pcall(run, seed)
    assert(ok, ("%s autograd graph seed %d: %s"):format(device, seed, tostring(problem)))
end
print(("PASS %s %d composed autograd graphs against plain Lua finite differences (seed %d)"):format(device, count, start))
