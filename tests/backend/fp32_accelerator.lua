-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "metal"
assert(device == "metal" or device == "rocm", "expected metal or rocm")
local accelerator = sm[device]
local available, reason = accelerator.is_available()
assert(available, reason)
if device == "metal" then
    accelerator.set_memory_limit(128 * 1024 * 1024)
else
    local info = accelerator.info()
    print(("ROCm device %s | HIP runtime %d"):format(info.gpu, info.hip_version))
end

local function equal(actual, expected, tolerance)
    local wanted = expected:to_table({ flat = true })
    assert(actual:dtype() == expected:dtype())
    local observed = actual:to_table({ flat = true })
    local shape = expected:shape()
    for axis, extent in ipairs(actual:shape()) do assert(shape[axis] == extent) end
    assert(#shape == #actual:shape() and #wanted == #observed)
    for index, value in ipairs(wanted) do
        if tolerance then
            assert(math.abs(observed[index] - value) <= tolerance * (1 + math.abs(value)),
                ("element %d: expected %.9g, got %.9g"):format(index, value, observed[index]))
        else
            assert(observed[index] == value, ("element %d mismatch"):format(index))
        end
    end
end

local function views_and_gradients()
    local source = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, { 3, 3 }):requires_grad_()
    local a = source:to(device)
    local view = a:slice(1, 2, 3):transpose(1, 2)
    local cpu_view = source:slice(1, 2, 3):transpose(1, 2)
    equal(view:clone(), cpu_view)
    equal(view:clone({ memory_format = "contiguous" }), cpu_view)

    local b = sm.tensor({ 2, -1 }, nil, { device = device, requires_grad = true })
    local loss = ((a:slice(1, 2, 3):transpose(1, 2) * b) + 2):sum()
    assert(loss:device() == device and loss:get() == 18)
    loss:backward()
    check.tensor(source.grad, { 3, 3 }, { 0, 0, 0, 2, 2, 2, -1, -1, -1 })
    check.tensor(b.grad, { 2 }, { 15, 24 })
    local destination = sm.zeros({ 3, 3 }, { device = device })
    sm.no_grad(function() destination:slice(2, 2, 3):copy_(view) end)
    equal(destination, sm.tensor({ 0, 4, 7, 0, 5, 8, 0, 6, 9 }, { 3, 3 }))
    local temporary = (destination + 1):sum()
    destination:set_(55, 1, 1)
    assert(temporary:get() == 48 and destination:get(1, 1) == 55)
    local width_zero = sm.zeros({ 4, 0 }, { device = device })
    equal(width_zero:sum(2), sm.zeros({ 4 }))
    local empty_mean = width_zero:mean(2):get(1)
    assert(empty_mean ~= empty_mean)
    equal(width_zero:matmul(sm.zeros({ 0, 3 }, { device = device })), sm.zeros({ 4, 3 }))

    if device == "metal" then
        local before = accelerator.stats().command_buffers
        local value = sm.ones({ 64 }, { device = device })
        for _ = 1, 20 do value = value + 1 end
        assert(accelerator.stats().command_buffers == before)
        assert(value:get(1) == 21 and accelerator.stats().command_buffers == before + 1)
    end
    check.fails("unavailable on " .. device, function() a:var() end)
    check.fails("storage does not support", function() sm.zeros({}, { device = device, dtype = "float64" }) end)
end

local function matmul_and_reductions()
    local a = sm.arange(1, 31, 1, { dtype = "float32" }):reshape({ 2, 3, 5 }) * 0.125
    local b = sm.arange(1, 36, 1, { dtype = "float32" }):reshape({ 1, 7, 5 }):transpose(2, 3) * 0.0625
    local b_transposed = b:transpose(2, 3):to(device):transpose(2, 3)
    local batched = a:to(device):matmul(b_transposed)
    local wanted = a:matmul(b)
    equal(batched, wanted, 2e-6)
    equal(batched:sum({ 1, 3 }), wanted:sum({ 1, 3 }), 2e-6)
    equal(batched:max(2), wanted:max(2), 2e-6)
    equal(batched:argmax(3), wanted:argmax(3))
    equal(batched:min(3), wanted:min(3), 2e-6)
    local offset = a:to(device):select(1, 2)
    equal(offset:matmul(b_transposed:select(1, 1)), a:select(1, 2):matmul(b:select(1, 1)), 2e-6)
    local cpu_offset = a:select(1, 2)
    equal(offset:matmul(offset:transpose(1, 2)), cpu_offset:matmul(cpu_offset:transpose(1, 2)), 2e-6)
    local square = offset:slice(2, 2, 4)
    local cpu_square = cpu_offset:slice(2, 2, 4)
    equal(square * square:transpose(1, 2), cpu_square * cpu_square:transpose(1, 2))
end

local function model(device)
    local first = sm.nn.Linear(3, 5, 918, device)
    local second = sm.nn.Linear(5, 3, 919, device)
    return sm.nn.Module(function(self, input)
        return self.output(self.relu(self.hidden(input)))
    end):register_module("hidden", first):register_module("output", second):register_module("relu", sm.nn.ReLU())
end

local function training()
    local cpu, gpu = model("cpu"), model(device)
    local settings = { lr = 0.02, weight_decay = 0.05 }
    local baseline, optimizer = sm.optim.AdamW(cpu:parameters(), settings), sm.optim.AdamW(gpu:parameters(), settings)
    local input = sm.tensor({ 0, 1, 1, 3, -2, 1, 0.5, 1, -3, 2, 0, -2 }, { 4, 3 })
    local targets = sm.indices({ 1, 2, 3, 1 })
    local gpu_input, gpu_targets = input:to(device), targets:to(device)
    for _ = 1, 8 do
        baseline:zero_grad()
        optimizer:zero_grad()
        local expected = sm.nn.cross_entropy(cpu(input), targets)
        local loss = sm.nn.cross_entropy(gpu(gpu_input), gpu_targets)
        equal(loss, expected, 5e-6)
        expected:backward()
        loss:backward()
        baseline:step()
        optimizer:step()
        for index, parameter in ipairs(gpu:parameters()) do
            local counterpart = cpu:parameters()[index]
            equal(parameter, counterpart, 5e-6)
            equal(parameter.grad, counterpart.grad, 5e-6)
        end
    end
    local actual, expected = optimizer:state_dict().states, baseline:state_dict().states
    for index, state in ipairs(actual) do
        assert(state.step == 8 and state.step == expected[index].step)
        equal(state.first, expected[index].first, 5e-6)
        equal(state.second, expected[index].second, 5e-6)
    end
    local path = os.tmpname()
    local ok, failure = pcall(function()
        sm.checkpoint.save(path, { model = gpu, optimizer = optimizer }, { overwrite = true })
        local restored = model(device)
        local next_optimizer = sm.optim.AdamW(restored:parameters(), settings)
        sm.checkpoint.load(path, { model = restored, optimizer = next_optimizer })
        equal(restored(gpu_input), gpu(gpu_input))
        assert(next_optimizer:state_dict().states[1].step == 8)
    end)
    os.remove(path)
    assert(ok, failure)
    local invalid = sm.indices({ 1, 2, 4, 1 }, nil, { device = device })
    check.fails("class out of range", function() sm.nn.cross_entropy(gpu(gpu_input), invalid) end)
end

views_and_gradients()
matmul_and_reductions()
training()
accelerator.synchronize()
print("PASS " .. device .. " views, strided and batched matmul, reductions, and AdamW classification parity")
