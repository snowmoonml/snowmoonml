-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local device = arg[1] or "cpu"
local inputs = sm.tensor({ 1, 0, 0, 1 }, { 2, 2 }, { device = device })
local targets = sm.indices({ 1, 2 }, nil, { device = device })
local model = sm.nn.Linear(2, 2, 1729, device)
local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.02 })
local live_graphs = setmetatable({}, { __mode = "k" })

local function train()
    optimizer:zero_grad()
    local loss = sm.nn.cross_entropy(model(inputs), targets)
    live_graphs[loss] = true
    local value = loss:get()
    assert(value >= 0 and value < math.huge, "training became non-finite")
    loss:backward()
    optimizer:step()
    return value
end

local collect_interval, warmup = 10, 100
local initial, final, warm_reserved, warm_allocated, warm_heap
local start = os.clock()
for step = 1, 1000 do
    -- Warm for the worst case: all temporaries can survive until the next scope.
    -- The scope restarts LuaJIT's collector. After warmup it runs normally.
    if device == "cuda" and step <= warmup and (step - 1) % collect_interval == 0 then
        collectgarbage("stop")
    end
    final = train()
    initial = initial or final
    if step % collect_interval == 0 then
        sm.memory.scope(function() end)
        assert(next(live_graphs) == nil, "training kept an expired graph")
    end
    if device == "cuda" and step % warmup == 0 then
        local stats = sm.memory.stats()
        warm_allocated = warm_allocated or stats.allocated_bytes
        warm_reserved = warm_reserved or stats.reserved_bytes
        print(("cuda step %d | allocated %d bytes | reserved %d bytes")
            :format(step, stats.allocated_bytes, stats.reserved_bytes))
        assert(stats.allocated_bytes == warm_allocated, "live CUDA allocations changed after warmup")
        assert(stats.reserved_bytes == warm_reserved, "CUDA cache did not reuse its warmed capacity")
        assert(stats.pressure_retries == 0, "CUDA allocator retried under memory pressure")
    end
    if device == "cpu" and step % 100 == 0 then
        local heap = collectgarbage("count")
        warm_heap = warm_heap or heap
        assert(heap <= warm_heap + 128, "Lua heap grew after warmup")
    end
end
assert(final < 0.02 and final < initial, "stability workload did not learn")
print(("PASS %s 1000 training steps | %.6f to %.6f loss | %.3f CPU seconds")
    :format(device, initial, final, os.clock() - start))
