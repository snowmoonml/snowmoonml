-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local check = require("tests.check")
local settings = require("examples.run_settings")
local checkpoint = require("examples.training_checkpoint")
local scratch = assert(arg[1])
local config = scratch .. "/unit.settings.lua"

local function put(path, content)
    checkpoint.with_file(path, "wb", function(file) assert(file:write(content)) end)
end

local function contents(path)
    return checkpoint.with_file(path, "rb", function(file) return file:read("*a") end)
end

put(config, [=[
-- Recipe data
return {
    format = 1,
    steps = 3,
    data = 'space and \'quote\'.txt',
    metadata = { rate = 6e-4, negative = -0.5, values = { true, false, { ["x-y"] = "a\010b" } } },
}
]=])
local parsed = settings.read(config)
assert(parsed.steps == 3 and parsed.data == "space and 'quote'.txt")
assert(parsed.metadata.rate == 6e-4 and parsed.metadata.negative == -0.5)
assert(parsed.metadata.values[1] and parsed.metadata.values[2] == false)
assert(parsed.metadata.values[3]["x-y"] == "a\nb")

settings.write(scratch .. "/round-trip", parsed, false)
local decoded = settings.read(scratch .. "/round-trip.settings.lua")
assert(decoded.format == 1 and decoded.metadata.values[3]["x-y"] == "a\nb")
assert(decoded.metadata.values[2] == false and decoded.data == parsed.data)

for _, case in ipairs({
    { "return {steps = 5}", "unsupported settings format" },
    { "return {format = 2}", "unsupported settings format" },
    { "return {format = 1, steps = 1/3}", "expected }" },
    { "return {format = 1, steps = (function() while true do end end)()}", "expected a literal value" },
    { "return {format = 1, steps = os.execute('exit 0')}", "expected a literal value" },
    { "return {format = 1, steps = 1e999}", "expected a literal value" },
    { "return {format = 1, steps = 1, ['steps'] = 2}", "duplicate field steps" },
    { "return {format = 1, nested = {true, flag = false}}", "mixed fields and list entries" },
    { "return {format = 1} print('extra')", "unexpected text" },
    { "return {format = 1, nested = " .. string.rep("{", 30) .. string.rep("}", 30) .. "}", "nested too deeply" },
    { string.rep(" ", 65537), "exceeds 64 KiB" },
}) do
    put(config, case[1])
    check.fails(case[2], function() settings.read(config) end)
end

put(config, [[return {format = 1, steps = 3, data = "corpus.txt"}]])
local flags = { steps = "5", config = config }
local overrides, saved = settings.merge(config, flags, { "steps", "data" }, {})
assert(flags.steps == "5" and flags.data == "corpus.txt" and flags.device == nil)
assert(#overrides == 1 and overrides[1] == "steps" and saved.steps == 3)
put(config, [[return {format = 1, checkpoint = "output.chk"}]])
check.fails("unknown config field checkpoint", function() settings.merge(config, {}, {}, {}) end)

local destination = scratch .. "/atomic.chk"
put(destination, "previous")
check.fails("simulated write failure", function()
    checkpoint.atomic_write(destination, function(file)
        assert(file:write("partial"))
        error("simulated write failure")
    end)
end)
assert(contents(destination) == "previous")
os.remove(destination)
check.fails("already exists", function()
    checkpoint.atomic_write(destination, function(file)
        assert(file:write("losing writer"))
        put(destination, "concurrent writer")
    end, false)
end)
assert(contents(destination) == "concurrent writer")
checkpoint.atomic_write(destination, function(file) assert(file:write("replacement")) end, true)
assert(contents(destination) == "replacement")
print("PASS CPU settings grammar, precedence, and atomic no-clobber publication")
