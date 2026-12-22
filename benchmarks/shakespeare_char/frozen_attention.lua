-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local matmul = require("snowmoon.backend.cuda.matmul")
local runtime = require("snowmoon.backend.cuda.runtime").load()
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")
local tape = require("snowmoon.autograd.tape")
local tiled = require("snowmoon.ops.composites.tiled_attention")
local training = require("examples.tiny_gpt.shakespeare_char_training")
local read_data = require("examples.tiny_gpt.shakespeare_data")
local fixture = require("benchmarks.shakespeare_char.attention_fixture")

io.stdout:setvbuf("line")

ffi.cdef[[
struct sm_frozen_clock { long seconds, nanoseconds; };
int clock_gettime(int clock, struct sm_frozen_clock *time);
int cudaProfilerStart(void);
int cudaProfilerStop(void);
]]
local clock = ffi.new("struct sm_frozen_clock[1]")
local function now()
    assert(ffi.C.clock_gettime(1, clock) == 0)
    return tonumber(clock[0].seconds) + tonumber(clock[0].nanoseconds) / 1e9
end

local function sync()
    runtime.check(runtime.cudart.cudaDeviceSynchronize(), "synchronize attention benchmark")
end

local function bridge(path)
    return require("benchmarks.shakespeare_char.flash_bridge")(assert(path))
end

local function config(context, attention, dropout)
    return { context = context, width = 384, heads = 6, layers = 6, seed = 1337,
        matmul_precision = "bfloat16", attention_kernel = attention, dropout = dropout }
end

local function reductions(expected, actual)
    local delta = actual - expected
    return (delta * delta):sum():get(), (expected * expected):sum():get(), delta:abs():max():get()
end

local function relative(error, signal)
    return signal > 0 and math.sqrt(error / signal) or math.sqrt(error)
end

local function compare(name, expected, actual)
    local error, signal, max = reductions(expected, actual)
    local ratio = relative(error, signal)
    print(("%s | relative L2 %.8g | max abs %.8g"):format(name, ratio, max))
    return ratio, max
end

local function compare_group(name, expected, actual)
    local error, signal, max = 0, 0, 0
    for i, value in ipairs(expected) do
        local e, s, m = reductions(value, actual[i])
        error, signal, max = error + e, signal + s, math.max(max, m)
    end
    local ratio = relative(error, signal)
    print(("%s | relative L2 %.8g | max abs %.8g"):format(name, ratio, max))
    return ratio
end

local function alias(state)
    return tensor.alias(state, state.shape, state.strides, state.offset, state.count)
end

local function capture(corpus)
    registry.define{
        name = "benchmark_capture_attention", arity = 1, parameters = 1, internal = true, view = true,
        shape = function(inputs, snapshot) return { shape = inputs[1].shape, snapshot = snapshot } end,
        forward = { cuda = alias },
        backward = function(gradient, node)
            node.plan.snapshot.gradient = gradient:to("cuda")
            return gradient
        end,
    }
    local data = read_data(corpus)
    local eager = training(data, config(256, "eager", 0.2), "cuda", 64, 8)
    for _ = 1, 91 do eager:update() end
    eager:save("initial-step.chk")
    local candidate = training(data, config(256, "tiled", 0.2), "cuda", 64, 8)
    -- Use the same checkpoint intentionally for the one-update comparison.
    local candidate_recipe = candidate.recipe
    candidate.recipe = eager.recipe
    candidate:load("initial-step.chk", 92)
    candidate.recipe = candidate_recipe
    local initial = sm.no_grad(function()
        local values = {}
        for i, parameter in ipairs(candidate.parameters) do values[i] = parameter:to("cuda") end
        return values
    end)

    local snapshots = {}
    for _, i in ipairs({ 1, #eager.model.blocks }) do
        local snapshot = { layer = i }
        snapshots[#snapshots + 1] = snapshot
        local layer = eager.model.blocks[i].attention
        local original = layer._scaled_attention
        layer._scaled_attention = function(...)
            local output = original(...)
            if snapshot.arguments then return output end
            snapshot.arguments = { ... }
            return registry.call("benchmark_capture_attention", output, snapshot)
        end
    end

    local function update(run)
        local batches, logits = {}, nil
        local original = run.model.forward
        run.model.forward = function(...)
            local output = original(...)
            if not logits then logits = sm.no_grad(function() return output:to("cuda") end) end
            return output
        end
        local loss, norm = run:update(function(inputs, targets)
            batches[#batches + 1] = { inputs, targets }
        end)
        run.model.forward = original
        return loss, norm, logits, batches
    end

    local loss, norm, logits, batches = update(eager)
    for _, snapshot in ipairs(snapshots) do
        fixture.save("layer-" .. snapshot.layer .. ".smattn", snapshot.layer, snapshot.arguments, snapshot.gradient)
    end
    os.remove("initial-step.chk")
    local other_loss, other_norm, other_logits, other_batches = update(candidate)
    assert(eager.step == 92 and eager.position == candidate.position and eager.dropout_state() == candidate.dropout_state())
    sm.no_grad(function()
        for i, batch in ipairs(batches) do
            for slot, value in ipairs(batch) do assert((value - other_batches[i][slot]):abs():max():get() == 0) end
        end
        print(("Frozen update | step 92 | eager loss %.8f | tiled loss %.8f | norm delta %.8g")
            :format(loss, other_loss, math.abs(norm - other_norm)))
        assert(math.abs(loss - other_loss) < 0.005 and math.abs(norm - other_norm) < 0.012 * norm)
        assert(compare("Frozen logits", logits, other_logits) < 0.012)
        for index, block in ipairs(eager.model.blocks) do
            local gradients, others = {}, {}
            local comparison = candidate.model.blocks[index]:parameters()
            for i, parameter in ipairs(block:parameters()) do
                gradients[i], others[i] = parameter.grad, comparison[i].grad
            end
            assert(compare_group("Frozen gradients | layer " .. index, gradients, others) < 0.012)
        end
        local gradients, others = {}, {}
        for i, parameter in ipairs(eager.parameters) do
            gradients[i], others[i] = parameter.grad, candidate.parameters[i].grad
        end
        assert(compare_group("Frozen gradients | model", gradients, others) < 0.012)
        local updates, other_updates = {}, {}
        for i, value in ipairs(initial) do
            updates[i], other_updates[i] = eager.parameters[i] - value, candidate.parameters[i] - value
        end
        assert(compare_group("Frozen parameter updates", updates, other_updates) < 0.012)
        for i, optimizer in ipairs(eager.optimizers) do
            local expected, actual = optimizer:state_dict().states, candidate.optimizers[i]:state_dict().states
            for _, field in ipairs({ "first", "second" }) do
                local moments, other_moments = {}, {}
                for j, state in ipairs(expected) do
                    assert(state.step == actual[j].step)
                    moments[j], other_moments[j] = state[field], actual[j][field]
                end
                assert(compare_group(("Frozen moments | group %d | %s"):format(i, field), moments, other_moments) < 0.012)
            end
        end
    end)
    print("PASS frozen update with identical batch and dropout state")
end

local function synthetic(batch, heads, time, dropout)
    local draw = require("snowmoon.core.random")(1729 + time)
    local function make(shape)
        local value = tensor.empty(shape, "cpu", "float32")
        local state = tensor.state(value)
        for i = 0, state.count - 1 do state.buffer.data[i] = 2 * draw() - 1 end
        return value:to("cuda")
    end
    local packed = make({ batch, time, 3, heads, 64 })
    local gradient = make({ batch, time, heads, 64 }):permute({ 1, 3, 2, 4 })
    return { inputs = fixture.inputs(packed), gradient = gradient, time = time, heads = heads,
        dropout = dropout, seed = 4294967295 }
end

local function prepare(snapshot, online)
    local attention = sm.nn.Attention(snapshot.heads * 64, { heads = snapshot.heads, context = snapshot.time, device = "cuda" })
    local eager, mask = attention._scaled_attention, attention._causal
    local inputs = snapshot.inputs
    for _, value in ipairs(inputs) do value:requires_grad_() end
    local function native(q, k, v, _, divisor, dropout, seed)
        return tiled.call(q, k, v, divisor, dropout, seed, not online, not online)
    end
    local function calculate(operation, keep)
        local output = operation(inputs[1], inputs[2], inputs[3], mask, 8, snapshot.dropout, snapshot.seed)
        output:backward(snapshot.gradient)
        local result = keep and { output, inputs[1].grad, inputs[2].grad, inputs[3].grad }
        for _, value in ipairs(inputs) do value:zero_grad() end
        return result
    end
    return eager, native, function(operation, bf16, keep)
        if bf16 then return sm.memory.scope(matmul.with_fast_bfloat16, tape.single_use, inputs, calculate, operation, keep) end
        return sm.memory.scope(tape.single_use, inputs, calculate, operation, keep)
    end
end

local function tensor_bytes(value)
    local host = tensor.state(value:to("cpu"))
    return ffi.string(host.buffer.data, host.count * 4)
end

local function write_tensor_bytes(file, value)
    assert(file:write(tensor_bytes(value)))
end

local function delta_probe(paths)
    local backend = require("snowmoon.backend.cuda.tiled_attention")
    local select_delta = assert(backend.select_benchmark_delta, "load the delta benchmark backend before its registry")
    local seen_shortcut, seen_correction = false, false

    local function probe(snapshot, name)
        local eager, native, run = prepare(snapshot)
        local reference = run(eager, false, true)
        select_delta("direct")
        local direct = run(native, true, true)
        select_delta("shortcut")
        local shortcut = run(native, true, true)
        select_delta("corrected")
        local corrected = run(native, true, true)
        local replay = run(native, true, true)
        for i, label in ipairs({ "output", "dq", "dk", "dv" }) do
            local tag = ("Delta | %s | %s"):format(name, label)
            local original = compare(tag .. " | original shortcut vs direct", direct[i], shortcut[i])
            local error = compare(tag .. " | corrected shortcut vs direct", direct[i], corrected[i])
            compare(tag .. " | direct vs FP32", reference[i], direct[i])
            compare(tag .. " | corrected vs FP32", reference[i], corrected[i])
            assert(tensor_bytes(corrected[i]) == tensor_bytes(replay[i]), tag .. " replay changed")
            if i == 1 or i == 4 then
                assert(tensor_bytes(direct[i]) == tensor_bytes(corrected[i]), tag .. " must stay byte-identical")
            else
                seen_shortcut = seen_shortcut or original > 0
                seen_correction = seen_correction or error > 0
                assert(error <= 3e-4 and error <= math.max(3e-5, original / 4), tag .. " correction exceeded its error budget")
            end
        end
    end

    for _, time in ipairs({ 17, 256, 1024 }) do
        for _, dropout in ipairs({ 0, 0.2 }) do
            probe(synthetic(1, 1, time, dropout), ("context %d dropout %.2f"):format(time, dropout))
        end
    end
    for _, path in ipairs(paths) do probe(fixture.load(path, "cuda"), path) end
    assert(seen_shortcut and seen_correction, "both alternate row-sum implementations must execute")
    print("PASS corrected attention gradients, exact output and dV, and byte-identical seeded replay")
end

local function online_probe(paths)
    local backend = require("snowmoon.backend.cuda.tiled_attention")
    local select_online = assert(backend.select_benchmark_online, "load the online benchmark backend before its registry")
    local legacy_error, compensated_error = { 0, 0, 0, 0 }, { 0, 0, 0, 0 }
    local seen_change = {}

    local function probe(snapshot, name)
        local eager, native, run = prepare(snapshot)
        local reference = run(eager, false, true)
        local results = {}
        for _, mode in ipairs({ "direct", "online", "compensated", "compensated" }) do
            select_online(mode)
            results[#results + 1] = run(native, true, true)
        end
        local direct, legacy, compensated, replay = unpack(results)
        for i, label in ipairs({ "output", "dq", "dk", "dv" }) do
            local tag = ("Online | %s | %s"):format(name, label)
            local baseline = compare(tag .. " | direct vs FP32", reference[i], direct[i])
            local previous = compare(tag .. " | online vs FP32", reference[i], legacy[i])
            local error = compare(tag .. " | compensated vs FP32", reference[i], compensated[i])
            local change = compare(tag .. " | compensated vs direct", direct[i], compensated[i])
            assert(error <= math.max(5e-4, baseline * 1.15), tag .. " regressed against FP32")
            assert(change <= 0.005, tag .. " exceeded the production difference budget")
            assert(tensor_bytes(compensated[i]) == tensor_bytes(replay[i]), tag .. " replay changed")
            seen_change[i] = seen_change[i] or change > 0
            legacy_error[i] = legacy_error[i] + previous
            compensated_error[i] = compensated_error[i] + error
        end
    end

    for _, time in ipairs({ 17, 256, 1024 }) do
        for _, dropout in ipairs({ 0, 0.2 }) do
            probe(synthetic(1, 1, time, dropout), ("context %d dropout %.2f"):format(time, dropout))
        end
    end
    for _, path in ipairs(paths) do probe(fixture.load(path, "cuda"), path) end
    for _, i in ipairs({ 1, 4 }) do
        assert(seen_change[i] and compensated_error[i] < legacy_error[i],
            "the correction must run and improve aggregate output and dV accuracy")
    end
    print("PASS compensated online attention against FP32, real layer captures and byte-identical seeded replay")
end

local function check(snapshot, oracle, output_file)
    local eager, native, run = prepare(snapshot)
    local reference = oracle and sm.no_grad(oracle, snapshot) or run(eager, false, true)
    local same_precision = snapshot.time % 8 == 0 and run(eager, true, true)
        or sm.no_grad(require("benchmarks.shakespeare_char.attention_reference").rounded, snapshot)
    local candidate = run(native, true, true)
    local replay = run(native, true, true)
    local label = snapshot.layer and "layer " .. snapshot.layer or "context " .. snapshot.time
    for i, name in ipairs({ "output", "dq", "dk", "dv" }) do
        local tag = ("Parity | %s | %s"):format(label, name)
        local baseline, baseline_max = compare(tag .. " | BF16 eager vs reference", reference[i], same_precision[i])
        local actual, maximum = compare(tag .. " | tiled vs reference", reference[i], candidate[i])
        assert(actual <= math.max(2 * baseline, 1e-5) and maximum <= math.max(2 * baseline_max, 1e-7), tag)
        assert((candidate[i] - replay[i]):abs():max():get() == 0, "seeded tiled attention replay diverged")
        if output_file then write_tensor_bytes(output_file, candidate[i]) end
    end
end

local function operators(path)
    local flash = bridge(path)
    for _, time in ipairs({ 256, 512 }) do
        local snapshot = synthetic(8, 6, time)
        local eager, native, run = prepare(snapshot)
        local variants = { eager = eager, tiled = native, flash = flash.attention }
        local expected = run(eager, true, true)
        for _, name in ipairs({ "tiled", "flash" }) do
            local actual = run(variants[name], true, true)
            for i, label in ipairs({ "output", "dq", "dk", "dv" }) do
                assert(compare(("Bridge parity | %d | %s | %s"):format(time, name, label), expected[i], actual[i]) < 0.02)
            end
        end
        for _, name in ipairs({ "eager", "tiled", "flash", "flash", "tiled", "eager" }) do
            sm.memory.scope(function() end)
            sm.memory.empty_cache()
            flash.trim()
            for _ = 1, 4 do run(variants[name], true, false) end
            sync()
            local start, rounds = now(), 16
            for _ = 1, rounds do run(variants[name], true, false) end
            sync()
            print(("Operator | %d | %s | %.4f ms | Snowmoon reserved %d")
                :format(time, name, (now() - start) * 1000 / rounds, sm.memory.stats().reserved_bytes))
            if name == "flash" then flash.report() end
        end
    end
end

local function timing(corpus, context, backend, dropout, library, profile)
    local run = training(read_data(corpus), config(context, backend == "tiled" and "tiled" or "eager", dropout), "cuda", 64, 8)
    local flash
    if backend == "flash" then
        flash = bridge(library)
        for _, block in ipairs(run.model.blocks) do block.attention._scaled_attention = flash.attention end
    end
    for _ = 1, 2 do run:update() end
    sync()
    if profile then runtime.check(runtime.cudart.cudaProfilerStart(), "start attention training trace") end
    local start, updates = now(), profile and 1 or 4
    for _ = 1, updates do run:update(); sync() end
    local elapsed = now() - start
    if profile then runtime.check(runtime.cudart.cudaProfilerStop(), "stop attention training trace") end
    local stats = sm.memory.stats()
    print(("Update | %d | %s | dropout %.2f | %.3f ms | %.1f tokens/s | peak allocated %d | peak reserved %d")
        :format(context, backend, dropout, elapsed * 1000 / updates, context * 64 * updates / elapsed,
            stats.peak_allocated_bytes, stats.peak_reserved_bytes))
    if flash then flash.report() end
end

local mode = arg[1]
if mode == "capture" then
    capture(assert(arg[2]))
elseif mode == "check" then
    local reference = require("benchmarks.shakespeare_char.attention_reference")
    local output = os.getenv("SNOWMOON_ATTENTION_CHECK_OUTPUT")
    local file = output and assert(io.open(output, "wb"))
    for _, time in ipairs({ 17, 31 }) do check(synthetic(1, 1, time, 0.2), reference.scalar, file) end
    for _, time in ipairs({ 255, 256, 257, 511, 512, 513 }) do check(synthetic(1, 1, time, 0.2), nil, file) end
    for i = 2, #arg do check(fixture.load(arg[i], "cuda"), nil, file) end
    if file then
        -- Paired comparisons also cover the one-pass forward and output-based backward row sum.
        local _, online, run = prepare(synthetic(1, 1, 31, 0.2), true)
        for _, value in ipairs(run(online, true, true)) do write_tensor_bytes(file, value) end
        assert(file:close())
    end
    print("PASS Lua reference, context boundaries and saved attention fixture replay")
elseif mode == "operator" then
    operators(arg[2])
elseif mode == "timing" then
    timing(arg[2], tonumber(arg[3]), arg[4], tonumber(arg[5]), arg[6], arg[7] == "profile")
elseif mode == "delta-check" then
    delta_probe({ unpack(arg, 2) })
elseif mode == "online-check" then
    online_probe({ unpack(arg, 2) })
else
    error("expected capture, check, operator, timing, delta-check or online-check")
end
