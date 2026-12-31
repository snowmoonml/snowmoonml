-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local available, problem = sm.cuda.is_available()
assert(available, problem)
local api = require("snowmoon.backend.cuda.runtime").load()

local original = sm.tensor
local function default_cuda(create)
    return function(values, shape, options)
        local settings = { device = "cuda" }
        for key, value in pairs(options or {}) do
            settings[key] = value
        end
        return create(values, shape, settings)
    end
end
sm.tensor, sm.indices = default_cuda(original), default_cuda(sm.indices)

dofile("tests/ops.lua")
require("tests.backend.cuda.elementwise_test")
require("tests.backend.cuda.index_check_test")
require("tests.ops.primitives.order_test")("cuda")
require("tests.metrics.classification_test")("cuda")
require("tests.backend.cuda.matmul_test")
require("tests.backend.cuda.reductions_test")
require("tests.backend.cuda.mul_sum_test")
require("tests.backend.cuda.transfer_test")
assert(api.architecture and api.architecture <= api.capability, "CUDA kernels used an incompatible target")
print(("PASS CUDA device capability %d with NVRTC target compute_%d"):format(api.capability, api.architecture))
dofile("tests/autograd/backward_test.lua")
dofile("tests/ops/composites/cross_entropy_test.lua")
require("tests.ops.composites.logsumexp_test")("cuda")
require("tests.ops.composites.categorical_targets_test")("cuda")
require("tests.nn.conv1d_test")("cuda")
require("tests.nn.embedding_test")("cuda")
require("tests.nn.layer_norm_test")("cuda")
require("tests.nn.rms_norm_test")("cuda")
require("tests.nn.batch_norm_test")("cuda")
require("tests.nn.attention_test")("cuda")
require("tests.nn.scaled_dot_product_attention_test")("cuda")
require("tests.nn.rope_test")("cuda")
require("tests.jit.compile_test")("cuda")
require("tests.jit.fusion_test")("cuda")
require("tests.ops.composites.softmax_test")("cuda")
require("tests.ops.composites.gelu_test")("cuda")
require("tests.ops.primitives.silu_test")("cuda")
require("tests.nn.dropout_test")("cuda")
require("tests.core.bfloat16")("cuda")
require("tests.asr")("cuda")
require("tests.optim.adamw_cuda_test")

local host = original({ 1, 2, 3, 4 }, { 2, 2 }, { requires_grad = true })
local device = host:transpose(1, 2):to("cuda")
assert(device:device() == "cuda" and device:to("cpu"):device() == "cpu")
check.tensor(device:to("cpu"), { 2, 2 }, { 1, 3, 2, 4 })
local loss = (device ^ 2):sum():to("cpu")
loss:backward()
assert(host.grad:device() == "cpu")
check.tensor(host.grad, { 2, 2 }, { 2, 4, 6, 8 })
check.fails("devices must match", function() return host + device end)

local strided = sm.tensor({ 1, 0, 2, 0, 3, 0, 4, 0 }, { 2, 4 }):slice(2, 1, 3, 2)
check.tensor(strided:matmul(device):to("cpu"), { 2, 2 }, { 5, 11, 11, 25 })
local exponent = sm.tensor({ 2, 3 }):requires_grad_()
sm.pow(2, exponent):sum():backward()
check.tensor(exponent.grad, { 2 }, { 4 * math.log(2), 8 * math.log(2) }, 1e-5)

local batch = sm.tensor({ 1, 0, 0, 1 }, { 2, 2 })
local targets = sm.indices({ 1, 2 })
local weights = sm.tensor({ 0, 0, 0, 0 }, { 2, 2 }, { requires_grad = true })
local optimizer = sm.optim.AdamW({ weights }, { lr = 0.1 })
for _ = 1, 8 do
    optimizer:zero_grad()
    sm.nn.cross_entropy(batch:matmul(weights), targets):backward()
    optimizer:step()
end
local classification_loss = sm.no_grad(function() return sm.nn.cross_entropy(batch:matmul(weights), targets):get() end)
assert(classification_loss < 0.28, "CUDA training smoke test did not reduce loss")

collectgarbage("collect")
collectgarbage("collect")
local before = sm.memory.stats()
local function allocate_view()
    local base = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 })
    local view = base:transpose(1, 2)
    assert(sm.memory.stats().allocated_bytes > before.allocated_bytes)
    return view
end
local held = allocate_view()
collectgarbage("collect")
local live = sm.memory.stats()
assert(live.allocated_bytes > before.allocated_bytes and held:get(2, 1) == 2)
held = nil
collectgarbage("collect")
collectgarbage("collect")
local released = sm.memory.stats()
assert(released.allocated_bytes == before.allocated_bytes and released.reserved_bytes == live.reserved_bytes
    and released.cached_bytes - live.cached_bytes == live.allocated_bytes - released.allocated_bytes
    and released.allocated_bytes + released.cached_bytes == released.reserved_bytes)

print("PASS CUDA parity, cuBLAS and strided matmul, training, transfers, and allocator lifetime")
