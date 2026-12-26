-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")

local function values(value)
    local flat = value:to("cpu"):to_table({ flat = true })
    local result = {}
    for index = 1, #flat do result[index] = tonumber(flat[index]) end
    return result
end

local function equal_values(actual, expected, label)
    assert(#actual == #expected, label .. " length")
    for index = 1, #expected do
        assert(actual[index] == expected[index],
            ("%s [%d]: expected %s got %s"):format(label, index, tostring(expected[index]), tostring(actual[index])))
    end
end

-- Health reporting is JSON-serializable and reflects the named backend.
local health = sm.diagnostics.health(device)
assert(health.schema == "snowmoon.diagnostics.health.v1")
assert(health.device == device and health.available == true and health.status == "ok")
assert(type(health.luajit) == "string" and health.luajit ~= "" and type(health.os) == "string"
    and type(health.arch) == "string")
assert(sm.json.decode(sm.json.encode(health)).status == "ok")
if device == "cuda" then
    assert(type(health.gpu) == "string" and health.gpu ~= "")
    assert(type(health.capability) == "string" and health.capability:match("^%d+%.%d+$"))
    assert(type(health.driver) == "string" and health.driver ~= ""
        and type(health.runtime) == "string" and health.runtime ~= ""
        and type(health.nvrtc) == "string" and health.nvrtc ~= "")
    assert(health.free_bytes >= 0 and health.total_bytes > 0)
else
    assert(health.gpu == nil)
end
check.fails("health device must be cpu or cuda", function()
    sm.diagnostics.health("metal")
end)

-- Preflight publication probe checks writable/atomic checkpoint publication
-- without creating the planned checkpoint target.
local directory = os.tmpname()
os.remove(directory)
assert(os.execute("mkdir -p '" .. directory .. "'"))
local target = directory .. "/preflight.chk"
local probe_path = target .. ".preflight-publication-probe"
local base = {
    config = { model = { width = 8 }, steps = 2 },
    dataset = { identity = "infrastructure-fixture-v1" },
    seeds = { data = 17 },
    device = "cpu",
    precision = "float32",
    steps = 2,
    tokens_per_step = 4,
}
local function preflight(overrides)
    local options = {}
    for key, value in pairs(base) do options[key] = value end
    for key, value in pairs(overrides or {}) do options[key] = value end
    return sm.diagnostics.preflight(options)
end

local planned = preflight({ checkpoint_path = target, publication_probe = true, checkpoint_overwrite = false })
assert(planned.passed == true and planned.health.status == "ok" and planned.health.available == true)
assert(planned.checkpoint.exists == false)
assert(planned.checkpoint.publication_probe.published == true
    and planned.checkpoint.publication_probe.content_verified == true
    and planned.checkpoint.publication_probe.cleaned == true)
assert(io.open(target, "rb") == nil, "preflight publication probe must not create the checkpoint target")
assert(io.open(probe_path, "rb") == nil, "preflight publication probe must clean its temporary file")

local existing = assert(io.open(target, "wb"))
existing:write("existing-checkpoint\n")
existing:close()
check.fails("preflight checkpoint_path already exists", function()
    preflight({ checkpoint_path = target, checkpoint_overwrite = false })
end)
local existing_after_failure = assert(io.open(target, "rb"))
assert(existing_after_failure:read("*a") == "existing-checkpoint\n")
existing_after_failure:close()
local replacing = preflight({ checkpoint_path = target, checkpoint_overwrite = true, publication_probe = true })
assert(replacing.checkpoint.exists == true
    and replacing.checkpoint.publication_probe.published == true
    and io.open(probe_path, "rb") == nil)
local still_existing = assert(io.open(target, "rb"))
assert(still_existing:read("*a") == "existing-checkpoint\n")
still_existing:close()
check.fails("preflight publication_probe requires checkpoint_path", function()
    preflight({ publication_probe = true })
end)
check.fails("preflight publication_probe must be a boolean", function()
    preflight({ checkpoint_path = target, publication_probe = 1 })
end)
check.fails("preflight checkpoint_overwrite must be a boolean", function()
    preflight({ checkpoint_path = target, checkpoint_overwrite = 1 })
end)
os.remove(target)

-- Checkpoint publication is no-clobber by default, preserves the previous file
-- on failed overwrite, cleans atomic temporary files, and succeeds atomically.
local checkpoint_path = directory .. "/publication.chk"
local first = sm.tensor({ 1, 2, 3 }, { 3 })
local second = sm.tensor({ 4, 5 }, { 2 })
sm.checkpoint.save(checkpoint_path, { a = first, b = second })
check.fails("already exists", function()
    sm.checkpoint.save(checkpoint_path, { a = first, b = second })
end)
local loaded_a, loaded_b = sm.zeros({ 3 }), sm.zeros({ 2 })
sm.checkpoint.load(checkpoint_path, { a = loaded_a, b = loaded_b })
equal_values(values(loaded_a), { 1, 2, 3 }, "no-clobber a")
equal_values(values(loaded_b), { 4, 5 }, "no-clobber b")

local bad_component = {
    state_dict = function() return { invalid = function() end } end,
    prepare_load_state_dict = function() return function() end end,
}
check.fails("unsupported checkpoint value", function()
    sm.checkpoint.save(checkpoint_path, { bad = bad_component }, { overwrite = true })
end)
local preserved_a, preserved_b = sm.zeros({ 3 }), sm.zeros({ 2 })
sm.checkpoint.load(checkpoint_path, { a = preserved_a, b = preserved_b })
equal_values(values(preserved_a), { 1, 2, 3 }, "failed overwrite preserves original a")
equal_values(values(preserved_b), { 4, 5 }, "failed overwrite preserves original b")
local partials = assert(io.popen("find '" .. directory .. "' -maxdepth 1 -type f -name '*.partial.*'"))
local leaked_partials = partials:read("*a")
assert(partials:close())
assert(leaked_partials == "", "failed publication left partial files: " .. leaked_partials)

sm.checkpoint.save(checkpoint_path, {
    a = sm.tensor({ 10, 20, 30 }, { 3 }), b = sm.tensor({ 40, 50 }, { 2 }),
}, { overwrite = true })
local replaced_a, replaced_b = sm.zeros({ 3 }), sm.zeros({ 2 })
sm.checkpoint.load(checkpoint_path, { a = replaced_a, b = replaced_b })
equal_values(values(replaced_a), { 10, 20, 30 }, "overwrite a")
equal_values(values(replaced_b), { 40, 50 }, "overwrite b")

-- Failed checkpoint load is atomic across components: earlier components stay untouched.
local dest_a = sm.zeros({ 3 })
local dest_b_wrong = sm.zeros({ 3 })
check.fails("b: ", function()
    sm.checkpoint.load(checkpoint_path, { a = dest_a, b = dest_b_wrong })
end)
equal_values(values(dest_a), { 0, 0, 0 }, "failed load leaves earlier component untouched")
equal_values(values(dest_b_wrong), { 0, 0, 0 }, "failed load leaves mismatched component untouched")
local good_a, good_b = sm.zeros({ 3 }), sm.zeros({ 2 })
sm.checkpoint.load(checkpoint_path, { a = good_a, b = good_b })
equal_values(values(good_a), { 10, 20, 30 }, "atomic retry a")
equal_values(values(good_b), { 40, 50 }, "atomic retry b")

assert(os.execute("rm -rf '" .. directory .. "'"))
print(("PASS %s health, preflight publication probe, atomic checkpoint publication, and atomic resume rollback"):format(device))
