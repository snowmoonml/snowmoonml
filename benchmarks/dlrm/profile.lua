-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local runtime = require("snowmoon.backend.cuda.runtime").load()
local workload = require("benchmarks.dlrm.workload")
local random = require("snowmoon.core.random")
local now = require("benchmarks.clock")
ffi.cdef[[
int cudaProfilerStart(void);
int cudaProfilerStop(void);
]]

local batch = workload.bind(workload.batch(workload.batch_size, random(1729)), workload.batch_size, "cuda")
local model = workload.model("cuda")
local optimizer = sm.optim.AdamW(model:parameters(), workload.optimizer)
local function update()
    optimizer:zero_grad()
    local loss = workload.loss(model(batch), batch.labels)
    loss:backward()
    optimizer:step()
    return loss
end

for _ = 1, 10 do update() end
runtime.check(runtime.cudart.cudaDeviceSynchronize(), "warmup synchronization")
runtime.check(runtime.cudart.cudaProfilerStart(), "start DLRM trace")
local start = now()
local loss = update()
runtime.check(runtime.cudart.cudaDeviceSynchronize(), "timed update synchronization")
local elapsed = now() - start
runtime.check(runtime.cudart.cudaProfilerStop(), "stop DLRM trace")
print(("Profiled DLRM update %.3f ms | loss %.8g"):format(elapsed, loss:get()))
