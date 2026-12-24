-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
if device == "cuda" then assert(sm.cuda.is_available(), "CUDA is required for the CUDA custom operator tests") end

local function tensor(values, shape, tracked)
    return sm.tensor(values, shape, { device = device, requires_grad = tracked })
end

ffi.cdef[[
typedef struct {
    const float *input;
    float *output;
    uint64_t count, input_stride, output_stride;
    float scale;
} test_operator_scale;
]]

local cuda_source = [[
struct test_operator_scale {
    const float *input;
    float *output;
    unsigned long long count, input_stride, output_stride;
    float scale;
};
extern "C" __global__ void scale_vector(test_operator_scale args) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < args.count; i += (unsigned long long)blockDim.x * gridDim.x)
        args.output[i * args.output_stride] = args.input[i * args.input_stride] * args.scale;
}
]]

local function cpu_scale(ctx, input, output, factor)
    local read, write = ctx:read(input), ctx:write(output)
    local input_stride, output_stride = input:strides()[1], output:strides()[1]
    for index = 0, input:numel() - 1 do
        write[index * output_stride] = read[index * input_stride] * factor
    end
end

local function cuda_scale(ctx, input, output, factor)
    local args = ffi.new("test_operator_scale[1]", {{
        input = ctx:read(input), output = ctx:write(output), count = input:numel(),
        input_stride = input:strides()[1], output_stride = output:strides()[1], scale = factor,
    }})
    ctx:launch_cuda("scale_vector", input:numel(), args)
end

local escaped
local function forward(implementation)
    return function(ctx, x, factor)
        escaped = ctx
        local output = ctx:empty(x:shape())
        implementation(ctx, x, output, factor)
        return output, { factor = factor }
    end
end

local scale = sm.register_op("test::scale", {
    infer = function(input) return { shape = input:shape(), dtype = input:dtype() } end,
    forward = { cpu = forward(cpu_scale), cuda = forward(cuda_scale) },
    cuda_kernels = { scale_vector = cuda_source },
    backward = function(saved, dy) return dy * saved.factor, nil end,
    jvp = function(saved, _, tangent, factor_tangent)
        assert(factor_tangent == nil)
        return tangent and tangent * saved.factor or nil
    end,
})

local x = tensor({ 2, 4, 6, 8 }, { 4 }, true)
local y = scale(x:slice(1, 2, 4, 2), 3)
check.tensor(y, { 2 }, { 12, 24 })
y:backward(tensor({ 5, 7 }, { 2 }))
check.tensor(x.grad, { 4 }, { 0, 15, 0, 21 })
assert(x:version() == 0)
check.fails("context is no longer active", function() escaped:read(x) end)
check.tensor(scale(tensor({}, { 0 }), 2), { 0 }, {})
assert(sm.testing.gradcheck(scale, { x:slice(1, 2, 4, 2), 3 }))
assert(sm.testing.opcheck(scale, { tensor({}, { 0 }), 2 }))
assert(sm.testing.opcheck(scale, { x:slice(1, 2, 4, 2), 3 }))
assert(x:version() == 0)

local values = {}
for i = 1, 259 do values[i] = i end
local tail = scale(tensor(values), 2)
assert(tail:get(128) == 256 and tail:get(259) == 518)

local view = sm.register_op("test::view", {
    forward = { [device] = function(_, value) return value:transpose(1, 2), { input = value } end },
    aliases = { input = 1, kind = "view" },
    backward = function(_, dy) return dy:transpose(1, 2) end,
    jvp = function(_, _, tangent) return tangent and tangent:transpose(1, 2) or nil end,
})
local matrix = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, true)
local transposed = view(matrix)
assert(sm.testing.opcheck(view, { matrix }))
check.tensor(transposed, { 3, 2 }, { 1, 4, 2, 5, 3, 6 })
transposed:backward(tensor({ 2, 4, 6, 8, 10, 12 }, { 3, 2 }))
check.tensor(matrix.grad, { 2, 3 }, { 2, 6, 10, 4, 8, 12 })
local saved = view(matrix):sum()
sm.no_grad(function() transposed:set_(9, 1, 2) end)
assert(matrix:get(2, 1) == 9 and matrix:version() == 1)
check.fails("test::view saved value input was modified in place", function() saved:backward() end)

local implementation = device == "cuda" and cuda_scale or cpu_scale
local multiply_in_place = sm.register_op("test::multiply_", {
    forward = { [device] = function(ctx, value)
        implementation(ctx, value, value, 2)
        return value
    end },
    cuda_kernels = device == "cuda" and { scale_vector = cuda_source } or nil,
    mutates = { 1 }, aliases = { input = 1, kind = "identity" },
})
local mutable = tensor({ 2, 4 }, { 2 }, true)
assert(sm.testing.opcheck(multiply_in_place, { mutable }))
check.fails("tracked mutations require no_grad",
    function() sm.testing.opcheck(multiply_in_place, { mutable }, { backward = true }) end)
check.fails("writable input shares storage",
    function() sm.testing.opcheck(multiply_in_place, { mutable, mutable:reshape({ 2 }) }) end)
local stale = mutable:pow(2):sum()
check.fails("tracked mutations require no_grad", function() multiply_in_place(mutable) end)
assert(mutable:version() == 0 and mutable:get(1) == 2)
assert(sm.no_grad(multiply_in_place, mutable) == mutable and mutable:version() == 1)
check.tensor(mutable, { 2 }, { 4, 8 })
check.fails("saved input 1 was modified in place", function() stale:backward() end)
check.fails("writable input shares storage", function() sm.no_grad(multiply_in_place, mutable, mutable:reshape({ 2 })) end)

local fail_after_write = sm.register_op("test::fail_after_write", {
    forward = { [device] = function(ctx, value)
        escaped = ctx
        local data = ctx:write(value)
        if device == "cpu" then data[0] = 50 end
        error("deliberate operator failure")
    end },
    mutates = { 1 },
})
check.fails("deliberate operator failure", function() sm.no_grad(fail_after_write, mutable) end)
assert(mutable:version() == 2)
check.fails("context is no longer active", function() escaped:write(mutable) end)

local undeclared = sm.register_op("test::undeclared", {
    forward = { [device] = function(ctx, value)
        ctx:write(value)
        return value * 2
    end },
})
local ordinary = tensor({ 1, 2 })
check.fails("write requires a declared mutation", function() undeclared(ordinary) end)
assert(ordinary:version() == 0)
local undeclared_lua = sm.register_op("test::undeclared_lua", {
    forward = { [device] = function(_, value) return value:add_(2) end },
})
check.fails("cannot modify", function() undeclared_lua(ordinary) end)
local undeclared_alias = sm.register_op("test::undeclared_alias", {
    forward = { [device] = function(_, value) return value:reshape({ 1, 2 }) end },
})
check.fails("undeclared input alias", function() undeclared_alias(ordinary) end)
local wrong_alias = sm.register_op("test::wrong_alias", {
    forward = { [device] = function(_, value) return value * 2 end }, aliases = { input = 1, kind = "view" },
})
check.fails("did not alias its declared input", function() wrong_alias(ordinary) end)
check.fails("has no backward rule", function() undeclared(x) end)
check.fails("operation already registered", function()
    sm.register_op("test::scale", { forward = { cpu = function(_, value) return value * 2 end } })
end)
check.fails("namespaced", function() sm.register_op("scale", {}) end)
check.fails("reserved", function() sm.register_op("snowmoon::scale", {}) end)
local compiled_scale = sm.jit(function(v) return scale(v, 2) end)
check.tensor(compiled_scale(ordinary), { 2 }, { 2, 4 })
check.tensor(compiled_scale(x:slice(1, 2, 4, 2)), { 2 }, { 8, 16 })
check.tensor(sm.grad(function(v) return compiled_scale(v):sum() end)(ordinary), { 2 }, { 2, 2 })
check.fails("unavailable inside sm.jit without an infer function", function()
    sm.jit(function(v) return view(v) end)(matrix)
end)

-- Forward-mode differentiation uses an explicit operator JVP rule, including
-- through compiled replay and declared view aliases.
do
    local input = tensor({ 2, 4, 6, 8 }, { 4 })
    local direction = tensor({ 1, 2, 3, 4 }, { 4 })
    local value, tangent = sm.jvp(function(v) return scale(v, 3) end, { input }, { direction })
    check.tensor(value, { 4 }, { 6, 12, 18, 24 })
    check.tensor(tangent, { 4 }, { 3, 6, 9, 12 })
    local compiled_value, compiled_tangent = sm.jvp(function(v)
        return compiled_scale(v)
    end, { input }, { direction })
    check.tensor(compiled_value, { 4 }, { 4, 8, 12, 16 })
    check.tensor(compiled_tangent, { 4 }, { 2, 4, 6, 8 })
    local forward_matrix = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
    local forward_direction = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
    local matrix_value, matrix_tangent = sm.jvp(view, { forward_matrix }, { forward_direction })
    check.tensor(matrix_value, { 3, 2 }, { 1, 4, 2, 5, 3, 6 })
    check.tensor(matrix_tangent, { 3, 2 }, { 1, 4, 2, 5, 3, 6 })

    local no_jvp = sm.register_op("test::no_jvp", {
        forward = { [device] = function(_, v) return v * 2 end },
    })
    check.fails("jvp is unavailable for custom operator test::no_jvp", function()
        sm.jvp(no_jvp, { ordinary }, { ordinary })
    end)
    check.fails("in-place tensor writes are unavailable inside jvp", function()
        sm.jvp(function(v) return multiply_in_place(v) end, { mutable }, {
            tensor({ 1, 1 }, { 2 }),
        })
    end)
    local bad_jvp = sm.register_op("test::bad_jvp", {
        forward = { [device] = function(_, v) return v * 2 end },
        jvp = function(_, _, tangent) return tangent:slice(1, 1, 1) end,
    })
    check.fails("jvp for test::bad_jvp requires matching primal and tangent shapes", function()
        sm.jvp(bad_jvp, { input }, { direction })
    end)
    local tangent_mutator = sm.register_op("test::tangent_mutator", {
        forward = { [device] = function(_, v) return v * 2 end },
        jvp = function(_, _, tangent)
            tangent:set_(99, 1)
            return tangent
        end,
    })
    local tangent_before = direction:get(1)
    check.fails("cannot modify", function() sm.jvp(tangent_mutator, { input }, { direction }) end)
    assert(direction:get(1) == tangent_before, "failed custom operator jvp modified the tangent input")
    local operator_saved
    local saved_isolated = sm.register_op("test::saved_isolated", {
        forward = { [device] = function(_, v)
            local saved = { factor = 4 }
            operator_saved = saved
            return v * 2, saved
        end },
        backward = function(saved, dy) return saved.factor * dy end,
        jvp = function(saved, _, tangent)
            local factor = saved.factor
            saved.factor = 123
            return factor * tangent
        end,
    })
    local isolated_value, isolated_tangent = sm.jvp(saved_isolated, { input }, { direction })
    check.tensor(isolated_value, { 4 }, { 4, 8, 12, 16 })
    check.tensor(isolated_tangent, { 4 }, { 4, 8, 12, 16 })
    assert(operator_saved.factor == 4, "custom operator jvp mutated the saved table keys")
    local isolated_grad = sm.grad(function(v)
        return (saved_isolated(v) * direction):sum()
    end)(input)
    check.tensor(isolated_grad, { 4 }, { 4, 8, 12, 16 })
    local square_operator = sm.register_op("test::square_operator", {
        forward = { [device] = function(_, v) return v * v, { input = v } end },
        backward = function(saved, dy) return 2 * saved.input * dy end,
        jvp = function(saved, _, tangent) return 2 * saved.input * tangent end,
    })
    local tangent_grad = sm.grad(function(v)
        local _, derivative = sm.jvp(function(x) return square_operator(x) end, { v }, { direction })
        return derivative:sum()
    end)(input)
    check.tensor(tangent_grad, { 4 }, { 2 * direction:get(1), 2 * direction:get(2),
        2 * direction:get(3), 2 * direction:get(4) })
    local function scalar_square(v) return (square_operator(v) * direction):sum() end
    local reverse_gradient, reverse_hvp = sm.jvp(sm.grad(scalar_square), { input }, { direction })
    for index = 1, 4 do
        assert(reverse_gradient:get(index) == 2 * input:get(index) * direction:get(index))
        assert(reverse_hvp:get(index) == 2 * direction:get(index) * direction:get(index))
    end
    local nested_reverse = sm.grad(function(v)
        local gradient = sm.grad(scalar_square)(v)
        return (gradient * direction):sum()
    end)(input)
    for index = 1, 4 do
        assert(nested_reverse:get(index) == 2 * direction:get(index) * direction:get(index))
    end
    local recovered_value, recovered_tangent = sm.jvp(function(v) return v * 3 end, { input }, { direction })
    check.tensor(recovered_value, { 4 }, { 6, 12, 18, 24 })
    check.tensor(recovered_tangent, { 4 }, { 3, 6, 9, 12 })
end

print("PASS " .. device .. " named operators, native dispatch, gradients, forward-mode, and mutation/alias contracts")
