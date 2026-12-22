-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local device = arg[1]
local checkpoint = sm.checkpoint

local function fails(operation, ...)
    local ok, problem = pcall(operation)
    assert(not ok, "expected checkpoint failure")
    for _, pattern in ipairs({ ... }) do assert(tostring(problem):find(pattern, 1, true), problem) end
end

local weights = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device }):transpose(1, 2)
local ids = sm.indices({ 9007199254740993LL }, { 1 }, { dtype = "int64", device = device })
local cpu_weights = sm.tensor({ 0, 0, 0, 0 }, { 2, 2 })
local cpu_ids = sm.indices({ 0LL }, { 1 }, { dtype = "int64" })
checkpoint.save("probe.chk", { weights = weights, ids = ids })

local wrong_shape = sm.tensor({ 7, 8 }, { 2 })
local wrong_dtype = sm.indices({ 0 }, nil, { dtype = "int32" })
fails(function() checkpoint.load("probe.chk", { weights = wrong_shape, ids = wrong_dtype, extra = cpu_weights }) end,
    "weights: ", "ids: ", "missing component extra")
fails(function() checkpoint.load("probe.chk", { weights = cpu_weights, wrong = wrong_dtype }) end,
    "unexpected component ids", "missing component wrong")
assert(cpu_weights:get(1, 1) == 0 and cpu_weights:version() == 0, "incompatible checkpoint changed a valid component")

fails(function() checkpoint.save("probe.chk", { weights = wrong_shape, ids = ids }) end, "already exists")
local invalid = {
    state_dict = function() return { bad = math.huge } end,
    prepare_load_state_dict = function() error("unexpected load") end,
}
fails(function() checkpoint.save("probe.chk", { invalid = invalid }, { overwrite = true }) end, "must be finite")

checkpoint.load("probe.chk", { weights = cpu_weights, ids = cpu_ids })
assert(cpu_weights:get(1, 2) == 3 and cpu_weights:get(2, 1) == 2, "strided tensor checkpoint changed values")
assert(cpu_ids:get(1) == 9007199254740993LL, "checkpoint lost int64 precision")

local valid = { count = 1 }
function valid:state_dict() return { count = self.count } end
function valid:prepare_load_state_dict(state)
    assert(type(state.count) == "number", "invalid counter")
    return function() self.count = state.count end
end
checkpoint.save("probe.chk", { a = valid, z = weights }, { overwrite = true })
valid.count = 2
fails(function() checkpoint.load("probe.chk", { a = valid, z = wrong_shape }) end, "z: ")
assert(valid.count == 2, "incompatible checkpoint committed custom state")
checkpoint.load("probe.chk", { a = valid, z = cpu_weights })
assert(valid.count == 1, "checkpoint did not restore custom state")

local file = assert(io.open("probe.chk", "ab"))
assert(file:write("unexpected"))
assert(file:close())
fails(function() checkpoint.load("probe.chk", { a = valid, z = cpu_weights }) end, "trailing checkpoint data")
print("PASS checkpoint restores exact values and rejects incompatible or trailing data before mutation")
