-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local matmul = require("snowmoon.backend.cuda.matmul")
local runtime = require("snowmoon.backend.cuda.runtime").load()
local random = require("snowmoon.core.random")
local tape = require("snowmoon.autograd.tape")
local native = arg[1] == "native"
local candidate = native and require("benchmarks.shakespeare_char.tiled_attention")
    or require("benchmarks.shakespeare_char.flash_bridge")(assert(arg[1]))
local candidate_name = native and "Native tiled" or "Flash bridge"

ffi.cdef[[
struct sm_flash_time { long sec, nsec; };
int clock_gettime(int clock, struct sm_flash_time *time);
]]
local clock = ffi.new("struct sm_flash_time[1]")
local function now()
    assert(ffi.C.clock_gettime(1, clock) == 0)
    return tonumber(clock[0].sec) + tonumber(clock[0].nsec) / 1e9
end

local function probe(time, timed)
    local batch, heads, depth = 8, 6, 64
    local count = batch * heads * time * depth
    local draw = random(1729)
    local function values(size)
        local result = {}
        for i = 1, size do result[i] = 2 * draw() - 1 end
        return result
    end
    local cuda = { device = "cuda" }
    local qkv = sm.tensor(values(3 * count), { batch, time, 3, heads, depth }, cuda)
    local seed = sm.tensor(values(count), { batch, time, heads, depth }, cuda):permute({ 1, 3, 2, 4 })
    local inputs = {}
    for i = 1, 3 do inputs[i] = qkv:select(3, i):permute({ 1, 3, 2, 4 }):requires_grad_() end
    local attention = sm.nn.Attention(heads * depth, { heads = heads, context = time, device = "cuda" })
    local mask = attention._causal
    local function step(operation, sample, probability, draw_seed)
        return sm.memory.scope(matmul.with_fast_bfloat16, tape.single_use, inputs, function()
            local output = operation(inputs[1], inputs[2], inputs[3], mask, math.sqrt(depth), probability, draw_seed)
            output:backward(seed)
            local gradients = sample and { output, inputs[1].grad, inputs[2].grad, inputs[3].grad }
            for _, input in ipairs(inputs) do input:zero_grad() end
            return gradients
        end)
    end
    local function check(probability, draw_seed)
        local eager = step(attention._scaled_attention, true, probability, draw_seed)
        local tiled = step(candidate.attention, true, probability, draw_seed)
        local replay = native and step(candidate.attention, true, probability, draw_seed)
        for i, name in ipairs({ "output", "dq", "dk", "dv" }) do
            local delta = eager[i] - tiled[i]
            local error = math.sqrt((delta * delta):sum():get() / (eager[i] * eager[i]):sum():get())
            print(("Parity | %d | %s | relative L2 %.8g | dropout %.2f seed %s")
                :format(time, name, error, probability or 0, tostring(draw_seed)))
            assert(error < (native and 0.012 or 0.02), "tiled attention parity exceeded tolerance for " .. name)
            if replay then assert((tiled[i] - replay[i]):abs():max():get() == 0, "native tiled attention replay diverged") end
        end
    end
    check()
    local probability, draw_seed
    if native then
        probability, draw_seed = 0.2, 4294967295
        check(probability, draw_seed)
    end
    if native and time == 17 then
        local output = matmul.with_fast_bfloat16(candidate.attention, inputs[1], inputs[2], inputs[3], mask, math.sqrt(depth))
        sm.no_grad(function() output:add_(1) end)
        local ok, err = pcall(output.backward, output, seed)
        assert(not ok and err:find("saved output", 1, true), tostring(err))
        print("PASS saved-output version check")
    end
    if not timed then return end
    local function measure(operation, name)
        local count = 24
        sm.memory.scope(function() end)
        sm.memory.empty_cache()
        if candidate.trim then candidate.trim() end
        for _ = 1, 4 do step(operation, false, probability, draw_seed) end
        runtime.check(runtime.cudart.cudaDeviceSynchronize(), "warm up attention")
        local start = now()
        for _ = 1, count do step(operation, false, probability, draw_seed) end
        runtime.check(runtime.cudart.cudaDeviceSynchronize(), "finish attention")
        print(("Attention | %d | %s | %.4f ms forward and backward"):format(time, name, (now() - start) * 1000 / count))
        if candidate.report then
            candidate.report()
        else
            print(("Allocator | %d | %s | %d bytes reserved"):format(time, name, sm.memory.stats().reserved_bytes))
        end
    end
    measure(attention._scaled_attention, "Snowmoon eager")
    measure(candidate.attention, candidate_name)
    measure(candidate.attention, candidate_name)
    measure(attention._scaled_attention, "Snowmoon eager")
end

if native then probe(17, false) end
for _, time in ipairs({ 256, 512 }) do probe(time, arg[2] ~= "check") end
