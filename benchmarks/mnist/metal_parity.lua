-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local mnist = require("examples.mnist.mnist_data")
local lenet = require("examples.mnist.lenet_300_100_model")
local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")
local now = require("benchmarks.clock")

ffi.cdef("unsigned int alarm(unsigned int seconds);")

local directory, mode, path = arg[1] or "build/mnist", arg[2], arg[3]
local epoch_device = ({ ["--epoch-cpu"] = "cpu", ["--epoch-metal"] = "metal" })[mode or ""]
assert((mode == nil and path == nil) or ((mode == "--continuous" or epoch_device) and path == nil)
    or ((mode == "--checkpoint" or mode == "--replay") and path and not arg[4]),
    "usage: metal_parity.lua [mnist directory] [--checkpoint PATH | --replay PATH | --continuous | --epoch-cpu | --epoch-metal]")
local seed, batch_size, anchor = 1729, 60, 92
local steps = mode == "--replay" and 4 or 8
local mib, budget = 2^20, 128 * 2^20
local abs_tolerance, rel_tolerance = 2e-5, 2e-4
local settings = { lr = 0.0012, weight_decay = 0 }

local function make_model(device)
    local model = lenet(seed, device)
    return model, sm.optim.AdamW(model:parameters(), settings)
end

local function prepare_checkpoint(model, optimizer, batches)
    for step = 1, anchor do
        local images, labels = batches:next()
        assert(images, "incomplete checkpoint preparation")
        local loss = sm.memory.scope(function()
            optimizer:zero_grad()
            local value = sm.nn.cross_entropy(model(images), labels)
            local number = value:get()
            assert(number >= 0 and number < math.huge, "invalid CPU loss before replay")
            value:backward()
            optimizer:step()
            optimizer:zero_grad()
            return number
        end)
        if step % 20 == 0 or step == anchor then
            print(("CPU checkpoint preparation | step %d/%d | batch loss %.7f"):format(step, anchor, loss))
        end
    end
    sm.checkpoint.save(path, { model = model, optimizer = optimizer, batches = batches })
    print(("Saved CPU checkpoint after update %d"):format(anchor))
end

local function compare(name, reference, actual, absolute, relative)
    local a, b = tensor.state(reference), tensor.state(actual:to("cpu"))
    assert(layout.same_shape(a.shape, b.shape) and layout.is_contiguous(a) and layout.is_contiguous(b), name .. " layout")
    assert(a.buffer.dtype == "float32" and b.buffer.dtype == a.buffer.dtype, name .. " dtype")
    local left, right, max_error = a.buffer.data + a.offset, b.buffer.data + b.offset, 0
    for index = 0, a.count - 1 do
        local x, y = left[index], right[index]
        if not (math.abs(x) < math.huge and math.abs(y) < math.huge) then
            error(("%s[%d] non-finite (CPU %.9g, Metal %.9g)"):format(name, index + 1, x, y), 0)
        end
        local difference = math.abs(x - y)
        if difference > absolute + relative * math.abs(x) then
            error(("%s[%d] diverged (CPU %.9g, Metal %.9g, delta %.3g)"):format(name, index + 1, x, y, difference), 0)
        end
        max_error = math.max(max_error, difference)
    end
    return max_error
end

local function check_step(step, a, b, baseline, optimizer, cpu, metal, images, labels)
    baseline:zero_grad()
    optimizer:zero_grad()
    local gpu_labels = labels:to("metal")
    local expected, actual = cpu(images), metal(images:to("metal"))
    local logits_error = compare("logits", expected, actual, abs_tolerance, rel_tolerance)
    local cpu_loss = sm.nn.cross_entropy(expected, labels)
    local gpu_loss = sm.nn.cross_entropy(actual, gpu_labels)
    local loss_error = compare("loss", cpu_loss, gpu_loss, abs_tolerance, rel_tolerance)

    cpu_loss:backward()
    gpu_loss:backward()
    local grad_error, weight_error, moment_error = 0, 0, 0
    for i, parameter in ipairs(a) do
        grad_error = math.max(grad_error, compare("gradient " .. i, parameter.grad, b[i].grad,
            abs_tolerance, rel_tolerance))
    end
    baseline:step()
    optimizer:step()
    local reference_state, metal_state = baseline:state_dict().states, optimizer:state_dict().states
    for i, parameter in ipairs(a) do
        weight_error = math.max(weight_error, compare("weight " .. i, parameter, b[i], abs_tolerance, rel_tolerance))
        local reference, current = reference_state[i], metal_state[i]
        assert(reference.step == step and current.step == step, "optimizer update count mismatch")
        for _, key in ipairs({ "first", "second" }) do
            moment_error = math.max(moment_error,
                compare(key .. " moment " .. i, reference[key], current[key], abs_tolerance, rel_tolerance))
        end
    end
    return cpu_loss:get(), gpu_loss:get(), logits_error, loss_error, grad_error, weight_error, moment_error
end

local function check_finite(name, value)
    local state = tensor.state(value:to("cpu"))
    local data = state.buffer.data
    for offset = 0, state.count - 1 do
        local number = data[offset]
        if not (math.abs(number) < math.huge) then
            error(("%s[%d] is non-finite"):format(name, offset + 1), 0)
        end
    end
end

local function load_dataset(split)
    return mnist(directory .. "/" .. split .. "-images-idx3-ubyte", directory .. "/" .. split .. "-labels-idx1-ubyte")
end

local function evaluate(model, dataset, device)
    local correct, total, loss = 0, 0, 0
    for images, labels in dataset:batches(256) do
        local batch_loss, predicted = sm.memory.scope(function()
            local logits = model(images:to(device))
            local value = sm.nn.cross_entropy(logits, labels:to(device)):get()
            assert(value >= 0 and value < math.huge, "invalid evaluation loss")
            return value, logits:argmax(2, false, "int32"):to_table()
        end)
        local expected = labels:to_table()
        for index, label in ipairs(expected) do
            if predicted[index] == label then correct = correct + 1 end
        end
        total, loss = total + #expected, loss + batch_loss * #expected
    end
    assert(total == 10000, "expected the complete MNIST test split")
    print(("Test loss %.8f | accuracy %.2f%% (%d/%d)"):format(loss / total, 100 * correct / total, correct, total))
end

local function continuous(batches, device, full_epoch)
    local on_metal = device == "metal"
    if on_metal then sm.metal.set_memory_limit(budget) end
    local started = now()
    local model, optimizer = make_model(device)
    local parameters = model:parameters()
    local total = full_epoch and 1000 or 180
    local lowest, highest, total_loss = math.huge, 0, 0
    print(("LeNet-300-100 continuous %s | seed %d | %d updates | batch %d%s")
        :format(device, seed, total, batch_size, on_metal and (" | %d MiB budget"):format(budget / mib) or ""))
    for step = 1, total do
        local images, labels = batches:next()
        assert(images, "incomplete continuous run")
        optimizer:zero_grad()
        local loss = sm.nn.cross_entropy(model(images:to(device)), labels:to(device))
        local value = loss:get()
        assert(value >= 0 and value < math.huge, ("invalid loss at update %d: %s"):format(step, tostring(value)))
        total_loss = total_loss + value
        loss:backward()
        optimizer:step()
        if on_metal then sm.metal.synchronize() end
        if step == anchor + 1 or step == 96 or step == 171 or step == total then
            local moments = optimizer:state_dict().states
            for index, parameter in ipairs(parameters) do
                check_finite("gradient " .. index, parameter.grad)
                check_finite("parameter " .. index, parameter)
                assert(moments[index].step == step, "optimizer update count mismatch")
                check_finite("first moment " .. index, moments[index].first)
                check_finite("second moment " .. index, moments[index].second)
            end
            print(("finite-value check passed at update %d"):format(step))
        end
        local detail = ""
        if on_metal then
            local stats = sm.metal.stats()
            assert(stats.peak_driver_allocated_bytes <= budget, "Metal footprint exceeded the diagnostic budget")
            detail = (" | Metal %.2f MiB current / %.2f MiB peak | pressure collections %d")
                :format(stats.driver_allocated_bytes / mib, stats.peak_driver_allocated_bytes / mib, stats.pressure_collections)
            if full_epoch and step % 250 == 0 then
                loss = nil
                sm.memory.scope(function() end)
                local settled = sm.metal.stats().driver_allocated_bytes
                lowest, highest = math.min(lowest, settled), math.max(highest, settled)
                print(("Metal after collection at update %d | %.2f MiB"):format(step, settled / mib))
            end
        end
        if not full_epoch or step == 1 or step % 100 == 0 or step == 171 then
            print(("step %d | loss %.7f%s"):format(step, value, detail))
        end
    end
    print(("PASS continuous %s LeNet updates 1-%d in %.2f s | mean loss %.8f")
        :format(on_metal and "Metal" or "CPU", total, (now() - started) / 1000, total_loss / total))
    if full_epoch then
        if on_metal then assert(highest - lowest <= 4 * mib, "Metal memory grew between collected training updates") end
        sm.no_grad(evaluate, model, load_dataset("t10k"), device)
        if on_metal then
            local stats = sm.metal.stats()
            assert(stats.peak_driver_allocated_bytes <= budget, "Metal footprint exceeded the diagnostic budget in evaluation")
            print(("Metal end-to-end peak %.2f MiB | pressure collections %d"):format(
                stats.peak_driver_allocated_bytes / mib, stats.pressure_collections))
        end
    end
end

-- Keep the diagnostic bounded even if a GPU call stalls.
ffi.C.alarm(epoch_device == "cpu" and 60 or (epoch_device == "metal" and 45 or (mode == "--checkpoint" and 30 or 15)))
io.stdout:setvbuf("line")
local dataset = load_dataset("train")
assert(dataset.size == 60000, "expected the complete MNIST training split")
local batches = dataset:batches(batch_size, seed + 1)
if mode == "--continuous" or epoch_device then
    continuous(batches, epoch_device or "metal", epoch_device ~= nil)
    ffi.C.alarm(0)
    return
end
local cpu, baseline = make_model("cpu")
if mode == "--checkpoint" then
    prepare_checkpoint(cpu, baseline, batches)
    ffi.C.alarm(0)
    return
end

sm.metal.set_memory_limit(budget)
local metal, optimizer = make_model("metal")
local a, b = cpu:parameters(), metal:parameters()
local start = 0
if mode == "--replay" then
    sm.checkpoint.load(path, { model = cpu, optimizer = baseline, batches = batches })
    sm.checkpoint.load(path, { model = metal, optimizer = optimizer, batches = batches })
    assert(batches:state_dict().position == batch_size * anchor, "unexpected batch position at replay")
    start = anchor
end
sm.no_grad(function()
    for i, parameter in ipairs(a) do compare("initial parameter " .. i, parameter, b[i], 0, 0) end
    if start > 0 then
        local reference, actual = baseline:state_dict().states, optimizer:state_dict().states
        for i, state in ipairs(reference) do
            assert(state.step == start and actual[i].step == start, "unexpected AdamW checkpoint update count")
            compare("initial first moment " .. i, state.first, actual[i].first, 0, 0)
            compare("initial second moment " .. i, state.second, actual[i].second, 0, 0)
        end
    end
end)

print(("LeNet-300-100 CPU/Metal | seed %d | updates %d-%d | batch %d | %d MiB budget")
    :format(seed, start + 1, start + steps, batch_size, budget / mib))
local step = start
for images, labels in batches do
    step = step + 1
    local ok, cpu_loss, metal_loss, logits, loss, gradient, weight, moments =
        pcall(sm.memory.scope, check_step, step, a, b, baseline, optimizer, cpu, metal, images, labels)
    if not ok then error(("update %d: %s"):format(step, cpu_loss), 0) end
    local stats = sm.metal.stats()
    assert(stats.driver_allocated_bytes <= budget, "Metal footprint exceeded the diagnostic budget")
    print(("step %d | loss %.7f / %.7f | max delta logits %.3g loss %.3g gradients %.3g weights %.3g moments %.3g"
        .. " | Metal %.2f MiB live / %.2f MiB peak"):format(step, cpu_loss, metal_loss, logits, loss, gradient, weight,
        moments, stats.driver_allocated_bytes / mib, stats.peak_driver_allocated_bytes / mib))
    if step == start + steps then break end
end
assert(step == start + steps, "incomplete diagnostic")
sm.metal.synchronize()
ffi.C.alarm(0)
print("PASS matched LeNet CPU and Metal updates")
