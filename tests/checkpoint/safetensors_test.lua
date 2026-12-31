-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local check = require("tests.check")
local files = require("snowmoon.core.checkpoint_file")
local core_tensor = require("snowmoon.core.tensor")
local device = arg[1] or "cpu"

local prefix = os.tmpname()
local path, copy = prefix .. ".safetensors", prefix .. ".copy.safetensors"
local index_path = prefix .. ".safetensors.index.json"

local function write_fixture(header, data)
    files.with_file(path, "wb", function(file)
        local word = ffi.new("uint64_t[1]", #header)
        assert(file:write(ffi.string(word, 8), header, data or ""))
    end)
end

local function bytes(filename)
    return files.with_file(filename, "rb", function(file) return file:read("*a") end)
end

local function formats()
    local tensors = {
        weight = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, { device = device }):transpose(1, 2),
        empty = sm.zeros({ 2, 0 }, { device = device }),
        wide = sm.tensor({ 1 + 2^-40, -0.0 }, nil, { device = device, dtype = "float64" }),
        scalar = sm.tensor({ 42 }, {}, { device = device, dtype = "int32" }),
        ["\226\152\131\n\"\\"] = sm.tensor({ 1.5, -0.5 }, { 2 }, { device = device, dtype = "bfloat16" }),
        counter = sm.tensor({ 9007199254740993LL }, { 1 }, { device = device, dtype = "int64" }),
        valid = sm.tensor({ true, false }, { 2 }, { device = device, dtype = "bool" }),
        special = sm.tensor({ -0.0, math.huge, 0 / 0 }, { 3 }, { device = device }),
    }
    sm.checkpoint.write_tensors(path, tensors, { metadata = { provenance = "demo\n\240\159\140\153" } })
    local actual, metadata = sm.checkpoint.read_tensors(path)
    check.tensor(actual.weight, { 3, 2 }, { 1, 4, 2, 5, 3, 6 }, 0)
    assert(actual.weight:device() == "cpu" and actual.empty:numel() == 0)
    assert(actual.scalar:dtype() == "int32" and #actual.scalar:shape() == 0 and actual.scalar:get() == 42)
    assert(actual.counter:get(1) == 9007199254740993LL)
    assert(actual.wide:dtype() == "float64" and actual.wide:get(1) == 1 + 2^-40)
    assert(1 / actual.wide:get(2) == -math.huge)
    assert(actual.valid:dtype() == "bool")
    check.tensor(actual.valid, { 2 }, { true, false })
    check.tensor(actual["\226\152\131\n\"\\"], { 2 }, { 1.5, -0.5 }, 0)
    assert(1 / actual.special:get(1) == -math.huge and actual.special:get(2) == math.huge
        and actual.special:get(3) ~= actual.special:get(3))
    assert(metadata.provenance == "demo\n\240\159\140\153")
    sm.checkpoint.write_tensors(copy, actual, { metadata = metadata })
    assert(bytes(path) == bytes(copy), "Safetensors round trip changed tensor or metadata bytes")
    check.fails("already exists", function() sm.checkpoint.write_tensors(path, actual) end)
    local before = bytes(path)
    check.fails("reserved Safetensors tensor name", function()
        sm.checkpoint.write_tensors(path, { __metadata__ = actual.scalar }, { overwrite = true })
    end)
    assert(bytes(path) == before, "failed export replaced an existing file")
end

local function models()
    local weight = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device })
    local running = sm.ones({ 2 }, { device = device })
    local model = sm.nn.Linear(2, 2, 123, device, false):register_buffer("running", running)
    model:register_buffer("scratch", sm.ones({ 1 }, { device = device }), { persistent = false })
    local identity = model.weight
    sm.no_grad(function() model.weight:copy_(weight) end)
    sm.checkpoint.save_weights(path, model, { overwrite = true })
    check.fails("shape mismatch", function()
        local incorrect = sm.nn.Linear(2, 3, 123, device, false):register_buffer("running", sm.zeros({ 2 }, { device = device }))
        sm.checkpoint.load_weights(path, incorrect)
    end)

    sm.checkpoint.write_tensors(copy, { projection = weight:transpose(1, 2), running = running },
        { overwrite = true })
    check.fails("unexpected projection", function() sm.checkpoint.load_weights(copy, model) end)
    local imported = sm.checkpoint.read_tensors(copy)
    imported.weight, imported.projection = imported.projection:transpose(1, 2), nil
    model:load_state_dict(imported)
    local output = model(sm.tensor({ 2, 3 }, { 1, 2 }, { device = device }))
    check.tensor(output, { 1, 2 }, { 8, 18 }, 0)
    assert(sm.checkpoint.load_weights(path, model) == model and model.weight == identity)
    assert(model.scratch:get(1) == 1 and model.running == running)

    imported.weight, imported.running = weight:cast("bfloat16"), sm.zeros({ 2 })
    sm.checkpoint.write_tensors(copy, imported, { overwrite = true })
    check.fails("dtype mismatch", function() sm.checkpoint.load_weights(copy, model) end)
    assert(running:get(1) == 1 and weight:get(1, 2) == model.weight:get(1, 2))
end

local function named_reader()
    local weight = sm.tensor({ -0.0, 1.5, -2, 4 }, { 2, 2 }, { dtype = "bfloat16" })
    local bias = sm.tensor({ 1, 2 })
    sm.checkpoint.write_tensors(path, { weight = weight, bias = bias }, { overwrite = true, metadata = { tag = "named" } })
    local escaped
    local loaded, allocations = check.allocations(function()
        return sm.checkpoint.with_tensors(path, function(read, names, metadata)
            escaped = read
            assert(table.concat(names, ",") == "bias,weight" and metadata.tag == "named")
            check.fails("missing Safetensors tensor", function() read("other") end)
            check.fails("shape mismatch", function() read("weight", { shape = { 4 } }) end)
            check.fails("source dtype mismatch", function() read("weight", { source_dtype = "float32" }) end)
            check.fails("requires floating-point", function() read("weight", { dtype = "int32" }) end)
            return read("weight", { shape = { 2, 2 }, source_dtype = "bfloat16", dtype = "float32", device = device })
        end)
    end)
    assert(allocations == (device == "cpu" and 1 or 2), "named loading should allocate only the requested tensor and its transfer")
    assert(loaded:device() == device and loaded:dtype() == "float32" and not loaded:requires_grad())
    check.tensor(loaded, { 2, 2 }, { 0, 1.5, -2, 4 })
    assert(1 / loaded:get(1, 1) == -math.huge)
    check.fails("reader is closed", function() escaped("bias") end)
    check.fails("callback failure", function()
        sm.checkpoint.with_tensors(path, function(read)
            escaped = read
            error("callback failure")
        end)
    end)
    check.fails("reader is closed", function() escaped("bias") end)
    sm.checkpoint.with_tensors(path, function(read)
        check.tensor(read("weight"), { 2, 2 }, { 0, 1.5, -2, 4 })
        check.tensor(read("bias"), { 2 }, { 1, 2 })
        check.tensor(read("weight"), { 2, 2 }, { 0, 1.5, -2, 4 })
    end)
end

local function invalid_files()
    local scalar = '{"dtype":"F32","shape":[],"data_offsets":[0,4]}'
    write_fixture([=[{"__metadata__":{"note":"\u2603"}, "\u0061":]=] .. scalar .. '} ', "\0\0\0\0")
    local actual, metadata = sm.checkpoint.read_tensors(path)
    assert(actual.a:get() == 0 and metadata.note == "\226\152\131")

    local cases = {
        { '{"a":' .. scalar .. [=[,"\u0061":]=] .. scalar .. '}', "duplicate key" },
        { '{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}', "byte count does not match" },
        { '{"a":{"dtype":"F32","shape":[],"data_offsets":[1,5]}}', "invalid Safetensors offsets" },
        { '{"a":{"dtype":"F32","shape":[0],"data_offsets":[1,1]}}', "gap or overlap" },
        { '{"a":' .. scalar .. ',"b":' .. scalar .. '}', "gap or overlap" },
        { '{"a":{"dtype":"F32","shape":[0,9007199254740991,2],"data_offsets":[0,0]}}', "shape exceeds exact integer range" },
        { '{"a":{"dtype":"F32","shape":[9007199254740992],"data_offsets":[0,4]}}', "integer exceeds exact range" },
        { '{"a":{"dtype":"F32","shape":{},"data_offsets":[0,4]}}', "invalid Safetensors tensor descriptor" },
        { '{"__metadata__":{"label":0},"a":' .. scalar .. '}', "expected Safetensors string metadata" },
        { '{"__metadata__":[],"a":' .. scalar .. '}', "expected Safetensors string metadata" },
        { '{"\237\160\128":' .. scalar .. '}', "invalid UTF-8" },
        { [=[{"\uD800":]=] .. scalar .. '}', "unpaired surrogate" },
        { '{"a":' .. scalar .. '} x', "unexpected data after Safetensors header" },
        { '{}', "unindexed data" },
    }
    for _, case in ipairs(cases) do
        write_fixture(case[1], "\0\0\0\0")
        local _, allocations = check.allocations(function()
            check.fails(case[2], function() sm.checkpoint.read_tensors(path) end)
            check.fails(case[2], function()
                sm.checkpoint.with_tensors(path, function() error("invalid header reached the callback") end)
            end)
        end)
        assert(allocations == 0, "invalid Safetensors header allocated a tensor")
    end
    files.with_file(path, "wb", function(file) assert(file:write(string.rep("\255", 8))) end)
    check.fails("header exceeds size limit", function() sm.checkpoint.read_tensors(path) end)
end

local function fp16_import()
    local codes = ffi.new("uint16_t[11]", {
        0, 0x8000, 1, 0x03ff, 0x0400, 0x3c00, 0xfbff, 0x7c00, 0xfc00, 0x7e03, 0xfc40,
    })
    write_fixture('{"weight":{"dtype":"F16","shape":[1,11],"data_offsets":[0,22]}}',
        ffi.string(codes, ffi.sizeof(codes)))
    local native = sm.checkpoint.read_tensors(path).weight
    assert(native:dtype() == "float16" and native:get(1, 3) == 2^-24)
    check.fails("invalid Safetensors read option", function() sm.checkpoint.read_tensors(path, { float16 = "bfloat16" }) end)
    local device_values = sm.checkpoint.read_tensors(path, { device = "cpu" }).weight
    assert(device_values:device() == "cpu")
    check.fails("invalid Safetensors read option", function()
        sm.checkpoint.read_tensors(path, { device = "nonsense" })
    end)
    local values = sm.checkpoint.read_tensors(path, { float16 = "float32" }).weight
    assert(values:dtype() == "float32")
    local cast = sm.checkpoint.read_tensors(path, { float16 = "float32", dtype = "float64" }).weight
    assert(cast:dtype() == "float64" and cast:get(1, 6) == 1 and cast:get(1, 7) == -65504)
    local narrowed = sm.checkpoint.read_tensors(path, { dtype = "bfloat16" }).weight
    assert(narrowed:dtype() == "bfloat16")
    local narrow16 = sm.checkpoint.read_tensors(path, { dtype = "float16" }).weight
    assert(narrow16:dtype() == "float16")
    check.fails("invalid Safetensors read option", function()
        sm.checkpoint.read_tensors(path, { dtype = "int64" })
    end)
    check.fails("invalid Safetensors read option", function()
        sm.checkpoint.with_tensors(path, function() return true end, { dtype = "float32" })
    end)
    assert(1 / values:get(1, 1) == math.huge and 1 / values:get(1, 2) == -math.huge)
    assert(values:get(1, 3) == 2^-24 and values:get(1, 4) == 1023 * 2^-24 and values:get(1, 5) == 2^-14)
    assert(values:get(1, 6) == 1 and values:get(1, 7) == -65504)
    assert(values:get(1, 8) == math.huge and values:get(1, 9) == -math.huge
        and values:get(1, 10) ~= values:get(1, 10) and values:get(1, 11) ~= values:get(1, 11))
    local target = sm.nn.Linear(11, 1, 1, device, false)
    assert(sm.checkpoint.load_weights(path, target, { float16 = "float32" }) == target)
    assert(target.weight:get(1, 5) == 2^-14)
    assert(target.weight:get(1, 11) ~= target.weight:get(1, 11))
    local named = sm.checkpoint.with_tensors(path, function(read)
        return read("weight", { source_dtype = "float16", dtype = "float32", device = device })
    end, { float16 = "float32" })
    assert(named:get(1, 3) == 2^-24 and named:get(1, 7) == -65504 and named:get(1, 11) ~= named:get(1, 11))
end

local function extended_import()
    local sections = {
        { "u8", "U8", { 5 }, string.char(0, 1, 127, 128, 255) },
        { "i8", "I8", { 5 }, string.char(0, 1, 127, 128, 255) },
        { "i16", "I16", { 5 }, ffi.string(ffi.new("uint16_t[5]", { 0, 1, 32767, 32768, 65535 }), 10) },
        { "u16", "U16", { 4 }, ffi.string(ffi.new("uint16_t[4]", { 0, 1, 32768, 65535 }), 8) },
        { "u32", "U32", { 4 }, ffi.string(ffi.new("uint32_t[4]", { 0, 1, 2147483648, 4294967295 }), 16) },
        { "e4m3", "F8_E4M3", { 10 }, string.char(0, 1, 56, 126, 127, 128, 254, 184, 64, 120) },
        { "e5m2", "F8_E5M2", { 10 }, string.char(0, 1, 56, 124, 126, 128, 252, 184, 64, 120) },
    }
    local offset, header_parts, data_parts = 0, {}, {}
    for _, section in ipairs(sections) do
        local name, tag, shape, data = section[1], section[2], section[3], section[4]
        local shape_parts = {}
        for index, extent in ipairs(shape) do shape_parts[index] = tostring(extent) end
        header_parts[#header_parts + 1] = string.format('"%s":{"dtype":"%s","shape":[%s],"data_offsets":[%d,%d]}',
            name, tag, table.concat(shape_parts, ","), offset, offset + #data)
        data_parts[#data_parts + 1] = data
        offset = offset + #data
    end
    write_fixture("{" .. table.concat(header_parts, ",") .. "}", table.concat(data_parts))
    local actual = sm.checkpoint.read_tensors(path)
    assert(actual.u8:dtype() == "int32" and actual.i8:dtype() == "int32"
        and actual.i16:dtype() == "int32" and actual.u16:dtype() == "int32")
    check.tensor(actual.u8, { 5 }, { 0, 1, 127, 128, 255 }, 0)
    check.tensor(actual.i8, { 5 }, { 0, 1, 127, -128, -1 }, 0)
    check.tensor(actual.i16, { 5 }, { 0, 1, 32767, -32768, -1 }, 0)
    check.tensor(actual.u16, { 4 }, { 0, 1, 32768, 65535 }, 0)
    assert(actual.u32:dtype() == "int64" and actual.u32:get(1) == 0LL and actual.u32:get(2) == 1LL
        and actual.u32:get(3) == 2147483648LL and actual.u32:get(4) == 4294967295LL)
    assert(actual.e4m3:dtype() == "float32" and actual.e5m2:dtype() == "float32")
    assert(actual.e4m3:get(1) == 0 and actual.e4m3:get(2) == 0.001953125
        and actual.e4m3:get(3) == 1 and actual.e4m3:get(4) == 448
        and actual.e4m3:get(5) ~= actual.e4m3:get(5))
    assert(1 / actual.e4m3:get(6) == -math.huge and actual.e4m3:get(7) == -448
        and actual.e4m3:get(8) == -1 and actual.e4m3:get(9) == 2 and actual.e4m3:get(10) == 256)
    assert(actual.e5m2:get(1) == 0 and actual.e5m2:get(2) == 2^-16 and actual.e5m2:get(3) == 0.5)
    assert(actual.e5m2:get(4) == math.huge and actual.e5m2:get(5) ~= actual.e5m2:get(5))
    assert(1 / actual.e5m2:get(6) == -math.huge and actual.e5m2:get(7) == -math.huge)
    assert(actual.e5m2:get(8) == -0.5 and actual.e5m2:get(9) == 2 and actual.e5m2:get(10) == 32768)
    local named = sm.checkpoint.with_tensors(path, function(read)
        local first = read("u8", { source_dtype = "U8", dtype = "int32" })
        local second = read("u8", { source_dtype = "int32", dtype = "int32" })
        return first, second
    end)
    check.tensor(named, { 5 }, { 0, 1, 127, 128, 255 }, 0)
    local canonical = sm.checkpoint.with_tensors(path, function(read)
        return read("u8", { source_dtype = "int32", dtype = "int32" })
    end)
    check.tensor(canonical, { 5 }, { 0, 1, 127, 128, 255 }, 0)
end

local function mmap_reader()
    local source = {
        alpha = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { dtype = "float32" }),
        wide = sm.tensor({ 1 + 2^-40, -0.5 }, { 2 }, { dtype = "float64" }),
        counter = sm.tensor({ 9007199254740993LL }, { 1 }, { dtype = "int64" }),
        flag = sm.tensor({ true, false }, { 2 }, { dtype = "bool" }),
        half = sm.tensor({ 1.5, -0.5 }, { 2 }, { dtype = "bfloat16" }),
        empty = sm.zeros({ 2, 0 }, { dtype = "float32" }),
    }
    sm.checkpoint.write_tensors(path, source, { overwrite = true, metadata = { format = "mmap" } })
    local loaded, metadata = sm.checkpoint.read_tensors(path, { mmap = true })
    assert(metadata.format == "mmap")
    check.tensor(loaded.alpha, { 2, 2 }, { 1, 2, 3, 4 }, 0)
    assert(loaded.wide:dtype() == "float64" and loaded.wide:get(1) == 1 + 2^-40)
    assert(loaded.counter:get(1) == 9007199254740993LL)
    assert(loaded.flag:dtype() == "bool" and loaded.flag:get(1) == true and loaded.flag:get(2) == false)
    check.tensor(loaded.half, { 2 }, { 1.5, -0.5 }, 0)
    assert(loaded.empty:numel() == 0)
    for _, key in ipairs({ "alpha", "counter", "flag", "half" }) do
        local buffer = core_tensor.state(loaded[key]).buffer
        assert(buffer.readonly == true and buffer.owner ~= nil,
            "mmap tensor should be a zero-copy read-only view: " .. key)
    end
    assert(core_tensor.state(loaded.wide).buffer.readonly == nil,
        "unaligned mmap tensor should fall back to a copied tensor")
    check.fails("cannot write to read-only tensor storage", function()
        sm.no_grad(function() loaded.alpha:copy_(sm.zeros({ 2, 2 }, { dtype = "float32" })) end)
    end)
    local single = sm.checkpoint.read_tensor(path, "alpha", { mmap = true })
    check.tensor(single, { 2, 2 }, { 1, 2, 3, 4 }, 0)
    assert(core_tensor.state(single).buffer.readonly == true)
    check.fails("cannot write to read-only tensor storage", function()
        sm.no_grad(function() single:copy_(sm.zeros({ 2, 2 }, { dtype = "float32" })) end)
    end)
    local escaped_read, escaped_alias
    local callback_value = sm.checkpoint.with_tensors(path, function(read, names, metadata)
        assert(table.concat(names, ",") == "alpha,counter,empty,flag,half,wide")
        assert(metadata.format == "mmap")
        escaped_read = read
        local value = read("alpha")
        assert(core_tensor.state(value).buffer.readonly == true)
        local converted = read("wide", { dtype = "float32", shape = { 2 } })
        assert(converted:dtype() == "float32")
        check.tensor(converted, { 2 }, { 1, -0.5 }, 1e-5)
        escaped_alias = value
        return value
    end, { mmap = true })
    check.tensor(callback_value, { 2, 2 }, { 1, 2, 3, 4 }, 0)
    check.fails("reader is closed", function() escaped_read("counter") end)
    if device == "cuda" then
        local uploaded, allocations = check.allocations(function()
            return sm.checkpoint.read_tensor(path, "alpha", { mmap = true, device = "cuda" })
        end)
        assert(allocations == 1, "native mmap upload should allocate only the CUDA destination")
        assert(uploaded:device() == "cuda" and not core_tensor.state(uploaded).buffer.readonly)
        collectgarbage("collect")
        collectgarbage("collect")
        check.tensor(uploaded:to("cpu"), { 2, 2 }, { 1, 2, 3, 4 }, 0)
        uploaded:fill_(7)
        check.tensor(uploaded:to("cpu"), { 2, 2 }, { 7, 7, 7, 7 }, 0)
        check.tensor(callback_value, { 2, 2 }, { 1, 2, 3, 4 }, 0)
    end
    os.remove(path)
    collectgarbage(); collectgarbage()
    check.tensor(escaped_alias, { 2, 2 }, { 1, 2, 3, 4 }, 0)
    escaped_alias = nil
    collectgarbage(); collectgarbage()
    sm.checkpoint.write_tensors(path, source, { overwrite = true, metadata = { format = "mmap" } })
    check.fails("invalid Safetensors read option: mmap", function()
        sm.checkpoint.read_tensor(path, "alpha", { mmap = "yes" })
    end)
    check.fails("invalid Safetensors read option: mmap", function()
        sm.checkpoint.with_tensors(path, function() end, { mmap = "yes" })
    end)
    local shard_prefix = os.tmpname()
    local shard_index = shard_prefix .. ".safetensors.index.json"
    sm.checkpoint.write_tensors(shard_index, { alpha = source.alpha, counter = source.counter },
        { max_shard_size = 16, metadata = { owner = "mmap" } })
    local directory, filename = shard_index:match("^(.*)/([^/]+)$")
    local stem = filename:sub(1, #filename - #".safetensors.index.json")
    local shard_paths = { directory .. "/" .. stem .. "-00001-of-00002.safetensors",
        directory .. "/" .. stem .. "-00002-of-00002.safetensors" }
    local sharded_mapped, sharded_metadata = sm.checkpoint.read_tensors(shard_index, { mmap = true })
    assert(sharded_metadata.owner == "mmap")
    check.tensor(sharded_mapped.alpha, { 2, 2 }, { 1, 2, 3, 4 }, 0)
    assert(sharded_mapped.counter:get(1) == 9007199254740993LL)
    assert(core_tensor.state(sharded_mapped.alpha).buffer.readonly == true
        and core_tensor.state(sharded_mapped.counter).buffer.readonly == true)
    local sharded_escape
    local sharded_callback = sm.checkpoint.with_tensors(shard_index, function(read, names)
        assert(table.concat(names, ",") == "alpha,counter")
        sharded_escape = read
        return read("counter")
    end, { mmap = true })
    check.fails("unknown Safetensors tensor option: mmap", function()
        sm.checkpoint.with_tensors(shard_index, function(read) return read("counter", { mmap = false }) end,
            { mmap = true })
    end)
    assert(sharded_callback:get(1) == 9007199254740993LL)
    check.fails("reader is closed", function() sharded_escape("alpha") end)
    for _, shard_path in ipairs(shard_paths) do os.remove(shard_path) end
    os.remove(shard_index)
    collectgarbage(); collectgarbage()
    check.tensor(sharded_mapped.alpha, { 2, 2 }, { 1, 2, 3, 4 }, 0)
    assert(sharded_mapped.counter:get(1) == 9007199254740993LL)
    local second = os.tmpname() .. ".safetensors"
    sm.checkpoint.write_tensors(second, { alpha = source.alpha })
    local mapped = sm.checkpoint.read_tensors(second, { mmap = true })
    ffi.cdef[[
        int getpagesize(void);
        int mincore(void *addr, size_t len, void *vec);
    ]]
    local page_size = tonumber(ffi.C.getpagesize())
    local address = ffi.cast("uintptr_t", core_tensor.state(mapped.alpha).buffer.data)
    local page = ffi.cast("void *", address - address % page_size)
    local residency = ffi.new("uint8_t[1]")
    sm.checkpoint.write_tensors(second, { beta = sm.ones({ 17 }) }, { overwrite = true })
    check.tensor(sm.checkpoint.read_tensors(second, { mmap = true }).beta, { 17 }, {
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    }, 0)
    os.remove(second)
    collectgarbage(); collectgarbage()
    assert(ffi.C.mincore(page, page_size, residency) == 0, "a live mmap tensor lost its mapping")
    check.tensor(mapped.alpha, { 2, 2 }, { 1, 2, 3, 4 }, 0)
    local alias = mapped.alpha:transpose(1, 2)
    mapped.alpha = nil
    collectgarbage(); collectgarbage()
    check.tensor(alias, { 2, 2 }, { 1, 3, 2, 4 }, 0)
    alias = nil
    collectgarbage(); collectgarbage()
    local result = ffi.C.mincore(page, page_size, residency)
    -- macOS reports unmapped pages as nonresident, while Linux returns an error.
    assert(result == -1 or residency[0] % 2 == 0, "mmap survived the last tensor alias")
    local codes = ffi.new("uint16_t[11]", {
        0, 0x8000, 1, 0x03ff, 0x0400, 0x3c00, 0xfbff, 0x7c00, 0xfc00, 0x7e03, 0xfc40,
    })
    local sections = {
        { "weight", "F16", { 1, 11 }, ffi.string(codes, ffi.sizeof(codes)) },
    }
    local offset, header_parts, data_parts = 0, {}, {}
    for _, section in ipairs(sections) do
        local shape_parts = {}
        for index, extent in ipairs(section[3]) do shape_parts[index] = tostring(extent) end
        header_parts[#header_parts + 1] = string.format('"%s":{"dtype":"%s","shape":[%s],"data_offsets":[%d,%d]}',
            section[1], section[2], table.concat(shape_parts, ","), offset, offset + #section[4])
        data_parts[#data_parts + 1] = section[4]
        offset = offset + #section[4]
    end
    write_fixture("{" .. table.concat(header_parts, ",") .. "}", table.concat(data_parts))
    local widened = sm.checkpoint.read_tensors(path, { mmap = true, float16 = "float32" })
    assert(widened.weight:dtype() == "float32" and widened.weight:get(1, 3) == 2^-24
        and widened.weight:get(1, 7) == -65504 and widened.weight:get(1, 11) ~= widened.weight:get(1, 11))
    assert(core_tensor.state(widened.weight).buffer.readonly == nil,
        "widened mmap tensors should be copied writable tensors")
end

local function sharded_weights()
    local json = require("snowmoon.checkpoint.header_json")
    local first, second = json.quote(path:match("[^/]+$")), json.quote(copy:match("[^/]+$"))
    local weight = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 })
    local bias = sm.tensor({ 5, 6 })
    local model = sm.nn.Linear(2, 2, 1, device)
    local identity = model.weight
    local function index(weight_map)
        files.with_file(index_path, "wb", function(file)
            assert(file:write('\n{ "metadata": { "total_size": 24 }, "weight_map": ', weight_map, ' }\n'))
        end)
    end
    sm.checkpoint.write_tensors(path, { weight = weight }, { overwrite = true })
    sm.checkpoint.write_tensors(copy, { bias = bias }, { overwrite = true })
    local correct = '{"weight":' .. first .. ',"bias":' .. second .. '}'
    index(correct)
    local tensors, metadata = sm.checkpoint.read_tensors(index_path)
    assert(metadata.total_size == 24)
    check.tensor(tensors.weight, { 2, 2 }, { 1, 2, 3, 4 }, 0)
    check.tensor(tensors.bias, { 2 }, { 5, 6 }, 0)
    local cast_tensors = sm.checkpoint.read_tensors(index_path, { dtype = "float64", device = device })
    assert(cast_tensors.weight:dtype() == "float64" and cast_tensors.bias:dtype() == "float64"
        and cast_tensors.weight:device() == device and cast_tensors.bias:device() == device)
    check.tensor(cast_tensors.weight:to("cpu"), { 2, 2 }, { 1, 2, 3, 4 }, 0)
    check.tensor(cast_tensors.bias:to("cpu"), { 2 }, { 5, 6 }, 0)
    local single_tensor = sm.checkpoint.read_tensor(index_path, "weight", { dtype = "float64", device = device })
    assert(single_tensor:dtype() == "float64" and single_tensor:device() == device)
    check.tensor(single_tensor:to("cpu"), { 2, 2 }, { 1, 2, 3, 4 }, 0)
    check.fails("invalid Safetensors read option", function()
        sm.checkpoint.read_tensors(index_path, { dtype = "int64" })
    end)

    local escaped
    local value, allocations = check.allocations(function()
        return sm.checkpoint.with_tensors(index_path, function(read, names, details)
            escaped = read
            assert(table.concat(names, ",") == "bias,weight" and details.total_size == 24)
            check.fails("missing Safetensors tensor", function() read("unused") end)
            return read("bias", { shape = { 2 }, source_dtype = "float32", device = device })
        end)
    end)
    assert(allocations == (device == "cpu" and 1 or 2) and value:device() == device)
    check.fails("reader is closed", function() escaped("bias") end)
    check.fails("callback failure", function()
        sm.checkpoint.with_tensors(index_path, function(read)
            escaped = read
            check.tensor(read("weight"), { 2, 2 }, { 1, 2, 3, 4 }, 0)
            check.tensor(read("bias"), { 2 }, { 5, 6 }, 0)
            check.tensor(read("weight"), { 2, 2 }, { 1, 2, 3, 4 }, 0)
            error("callback failure")
        end)
    end)
    check.fails("reader is closed", function() escaped("weight") end)

    assert(sm.checkpoint.load_weights(index_path, model) == model and model.weight == identity)
    check.tensor(model(sm.tensor({ 2, 3 }, { 1, 2 }, { device = device })), { 1, 2 }, { 13, 24 }, 0)

    local bad_maps = {
        { '[]', "expected a nonempty" },
        { '{"weight":' .. first .. ',"\\u0077eight":' .. second .. '}', "duplicate key" },
        { '{"weight":"../external.safetensors"}', "invalid Safetensors shard path" },
        { '{"weight":"/external.safetensors"}', "invalid Safetensors shard path" },
        { '{"weight":"missing/' .. prefix:match("[^/]+$") .. '.safetensors"}', "missing/" },
        { '{"weight":' .. second .. ',"bias":' .. first .. '}', "index expected tensor" },
        { '{"weight":' .. first .. ',"bias":' .. second .. ',"extra":' .. second .. '}', "index expected tensor" },
    }
    for _, case in ipairs(bad_maps) do
        index(case[1])
        local _, invalid_allocations = check.allocations(function()
            check.fails(case[2], function()
                sm.checkpoint.with_tensors(index_path, function() error("invalid index reached the callback") end)
            end)
            check.fails(case[2], function() sm.checkpoint.load_weights(index_path, model) end)
        end)
        assert(invalid_allocations == 0, "invalid index allocated a tensor")
    end

    index(correct)
    sm.checkpoint.write_tensors(path, { weight = sm.zeros({ 2, 3 }) }, { overwrite = true })
    sm.checkpoint.write_tensors(copy, { bias = sm.zeros({ 2 }) }, { overwrite = true })
    check.fails("shape mismatch", function() sm.checkpoint.load_weights(index_path, model) end)
    check.tensor(model.bias, { 2 }, { 5, 6 }, 0)
    check.tensor(model.weight, { 2, 2 }, { 1, 2, 3, 4 }, 0)
    sm.checkpoint.write_tensors(copy, { bias = bias, more = bias }, { overwrite = true })
    check.fails("unlisted Safetensors tensor more", function() sm.checkpoint.read_tensors(index_path) end)
end

local function sharded_writer()
    local base = os.tmpname()
    local index = base .. ".safetensors.index.json"
    local function exists(path)
        local file = io.open(path, "rb")
        if file then file:close() return true end
        return false
    end
    local alpha = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device })
    local beta = sm.tensor({ 5, 6 }, { 2 }, { device = device })
    local gamma = sm.indices({ 7 }, { 1 }, { device = device })
    local flag = sm.tensor({ true, false }, { 2 }, { device = device, dtype = "bool" })
    local tensors = { alpha = alpha, beta = beta, gamma = gamma, flag = flag }
    local metadata = { framework = "snowmoon", note = "line\n\240\159\140\153" }
    do
        local first_shard = base .. "-00001-of-00003.safetensors"
        local second_shard = base .. "-00002-of-00003.safetensors"
        local third_shard = base .. "-00003-of-00003.safetensors"
        sm.checkpoint.write_tensors(index, tensors, { max_shard_size = 16, metadata = metadata })
        assert(exists(first_shard) and exists(second_shard) and exists(third_shard),
            "sharded write did not create expected shard files")
        assert(not exists(base .. "-00004-of-00003.safetensors"))
        local loaded, details = sm.checkpoint.read_tensors(index)
        check.tensor(loaded.alpha, { 2, 2 }, { 1, 2, 3, 4 }, 0)
        check.tensor(loaded.beta, { 2 }, { 5, 6 }, 0)
        assert(loaded.gamma:dtype() == "int64" and loaded.gamma:get(1) == 7LL)
        assert(loaded.flag:dtype() == "bool" and loaded.flag:get(1) == true and loaded.flag:get(2) == false)
        assert(details.framework == "snowmoon" and details.note == metadata.note and details.total_size == 34)
        local read_names
        sm.checkpoint.with_tensors(index, function(read, names, index_metadata)
            read_names = table.concat(names, ",")
            assert(index_metadata.total_size == 34 and index_metadata.framework == "snowmoon")
            check.tensor(read("flag"), { 2 }, { true, false })
        end)
        assert(read_names == "alpha,beta,flag,gamma")
        local before = bytes(index)
        check.fails("already exists", function()
            sm.checkpoint.write_tensors(index, tensors, { max_shard_size = 8 })
        end)
        assert(bytes(index) == before, "failed sharded write replaced existing index")
        assert(not exists(base .. "-00001-of-00004.safetensors"))

        local resharded = base .. ".round.safetensors.index.json"
        local reshard_first = base .. ".round-00001-of-00002.safetensors"
        local reshard_second = base .. ".round-00002-of-00002.safetensors"
        sm.checkpoint.write_tensors(resharded, loaded, { max_shard_size = 24, metadata = details })
        assert(exists(reshard_first) and exists(reshard_second))
        assert(not exists(base .. ".round-00001-of-00003.safetensors"))
        local again = sm.checkpoint.read_tensors(resharded)
        check.tensor(again.alpha, { 2, 2 }, { 1, 2, 3, 4 }, 0)
        check.tensor(again.beta, { 2 }, { 5, 6 }, 0)
        assert(again.gamma:get(1) == 7LL and again.flag:get(2) == false)
        os.remove(reshard_first)
        os.remove(reshard_second)
        os.remove(resharded)

        local files = require("snowmoon.core.checkpoint_file")
        local atomic_with_path = files.atomic_write_with_path
        local late_index = base .. ".late.safetensors.index.json"
        files.atomic_write_with_path = function(destination, write, ...)
            if destination == files.destination(late_index) then
                local write_index = write
                write = function(file, temporary)
                    write_index(file, temporary)
                    files.with_file(late_index, "wb", function(winner) assert(winner:write(before)) end)
                end
            end
            return atomic_with_path(destination, write, ...)
        end
        local saved, collision = pcall(sm.checkpoint.write_tensors, late_index, tensors, { max_shard_size = 16 })
        files.atomic_write_with_path = atomic_with_path
        assert(not saved and tostring(collision):find("already exists", 1, true))
        assert(bytes(late_index) == before)
        for shard = 1, 3 do
            assert(not exists(("%s.late-%05d-of-00003.safetensors"):format(base, shard)),
                "a losing index publication left a new shard")
        end
        check.tensor(sm.checkpoint.read_tensors(late_index).alpha, { 2, 2 }, { 1, 2, 3, 4 }, 0)
        os.remove(late_index)

        local atomic_write = files.atomic_write
        local calls, incomplete_shard = 0, nil
        files.atomic_write = function(destination, ...)
            if destination:match("%.safetensors$") then
                calls = calls + 1
                if calls == 2 then error("interrupted second shard") end
                incomplete_shard = destination
            end
            return atomic_write(destination, ...)
        end
        local changed = { alpha = alpha + 10, beta = beta + 10, gamma = gamma, flag = flag }
        local ok, problem = pcall(sm.checkpoint.write_tensors, index, changed,
            { max_shard_size = 16, overwrite = true })
        files.atomic_write = atomic_write
        assert(not ok and problem:find("interrupted second shard", 1, true))
        assert(bytes(index) == before and not exists(incomplete_shard))
        local unchanged = sm.checkpoint.read_tensors(index, { mmap = true })
        check.tensor(unchanged.alpha, { 2, 2 }, { 1, 2, 3, 4 }, 0)
        check.tensor(unchanged.beta, { 2 }, { 5, 6 }, 0)

        sm.checkpoint.with_tensors(index, function(read)
            check.tensor(read("alpha"), { 2, 2 }, { 1, 2, 3, 4 }, 0)
            sm.checkpoint.write_tensors(index, changed, { max_shard_size = 100, overwrite = true })
            check.tensor(read("beta"), { 2 }, { 5, 6 }, 0)
        end)
        local directory = index:match("^(.*/)")
        local weight_map = require("snowmoon.core.json").decode(bytes(index)).weight_map
        local single_shard = directory .. weight_map.alpha
        assert(weight_map.alpha == weight_map.gamma)
        assert(exists(single_shard))
        local overwritten = sm.checkpoint.read_tensors(index)
        check.tensor(overwritten.alpha, { 2, 2 }, { 11, 12, 13, 14 }, 0)
        check.tensor(overwritten.beta, { 2 }, { 15, 16 }, 0)
        assert(overwritten.gamma:get(1) == 7LL)
        check.tensor(unchanged.alpha, { 2, 2 }, { 1, 2, 3, 4 }, 0)
        os.remove(first_shard)
        os.remove(second_shard)
        os.remove(third_shard)
        os.remove(single_shard)

        local model_prefix = base .. ".model.safetensors.index.json"
        local model = sm.nn.Linear(2, 2, 1, device)
        local model_first = base .. ".model-00001-of-00002.safetensors"
        local model_second = base .. ".model-00002-of-00002.safetensors"
        sm.checkpoint.save_weights(model_prefix, model, { max_shard_size = 16 })
        assert(exists(model_first) and exists(model_second))
        local fresh = sm.nn.Linear(2, 2, 2, device)
        assert(sm.checkpoint.load_weights(model_prefix, fresh) == fresh)
        check.tensor(fresh(sm.tensor({ 2, 3 }, { 1, 2 }, { device = device })),
            { 1, 2 }, { model(sm.tensor({ 2, 3 }, { 1, 2 }, { device = device })):get(1, 1),
                model(sm.tensor({ 2, 3 }, { 1, 2 }, { device = device })):get(1, 2) }, 0)
        os.remove(model_first)
        os.remove(model_second)
        os.remove(model_prefix)

        local bad = base .. ".bad.safetensors.index.json"
        check.fails("max_shard_size requires a .safetensors.index.json path", function()
            sm.checkpoint.write_tensors(base .. ".safetensors", tensors, { max_shard_size = 16 })
        end)
        check.fails("Safetensors max_shard_size must be a positive exact integer", function()
            sm.checkpoint.write_tensors(bad, tensors, { max_shard_size = 0 })
        end)
        check.fails("Safetensors sharded write requires at least one tensor", function()
            sm.checkpoint.write_tensors(bad, {}, { max_shard_size = 16 })
        end)
        check.fails("reserved Safetensors tensor name", function()
            sm.checkpoint.write_tensors(bad, { __metadata__ = alpha }, { max_shard_size = 16 })
        end)
        check.fails("expected tensor for", function()
            sm.checkpoint.write_tensors(bad, { bad = {} }, { max_shard_size = 16 })
        end)
        check.fails("Safetensors index metadata total_size must be a non-negative exact integer", function()
            sm.checkpoint.write_tensors(bad, tensors, { max_shard_size = 16, metadata = { total_size = "x" } })
        end)
        check.fails("expected Safetensors string metadata", function()
            sm.checkpoint.write_tensors(bad, tensors, { max_shard_size = 16, metadata = { count = 1 } })
        end)
        check.fails("invalid Safetensors write option: typo", function()
            sm.checkpoint.write_tensors(bad, tensors, { typo = true })
        end)
        assert(not exists(bad))
    end
    os.remove(index)
end

local function sharded_publication_boundaries()
    local files = require("snowmoon.core.checkpoint_file")
    local base = os.tmpname()
    os.remove(base)
    local index = files.destination(base .. ".safetensors.index.json")
    local initial = { value = sm.tensor({ 1, 2 }, { 2 }, { device = device }) }
    local changed = { value = initial.value + 10 }
    local latest = { value = initial.value + 20 }

    local published_shard, rollback_synced
    local sync_parent = files.sync_parent
    files.sync_parent = function(path)
        if path:sub(-12) == ".safetensors" then
            published_shard = path
            assert(files.exists(path))
            error("injected shard sync failure")
        end
        sync_parent(path)
        if path == index then rollback_synced = not files.exists(published_shard) end
    end
    local ok, problem = pcall(sm.checkpoint.write_tensors, index, initial)
    files.sync_parent = sync_parent
    assert(not ok and tostring(problem):find("injected shard sync failure", 1, true))
    assert(rollback_synced and published_shard and not files.exists(published_shard) and not files.exists(index))

    local remove = os.remove
    local index_temporary
    os.remove = function(path)
        local index_filename = index:match("([^/]+)$")
        if not index_temporary and path:match("([^/]+)$"):find(index_filename .. ".partial.", 1, true) == 1 then
            index_temporary = path
            return nil, "injected index temporary cleanup failure"
        end
        return remove(path)
    end
    ok, problem = pcall(sm.checkpoint.write_tensors, index, initial)
    os.remove = remove
    assert(not ok and tostring(problem):find("injected index temporary cleanup failure", 1, true))
    assert(index_temporary and not files.exists(index_temporary))
    check.tensor(sm.checkpoint.read_tensors(index).value, { 2 }, { 1, 2 }, 0)
    local initial_index = bytes(index)

    local replaced_index
    files.sync_parent = function(path)
        if path == index and not replaced_index then
            replaced_index = bytes(path)
            sm.checkpoint.write_tensors(index, latest, { overwrite = true })
            error("injected overwritten index sync failure")
        end
        return sync_parent(path)
    end
    ok, problem = pcall(sm.checkpoint.write_tensors, index, changed, { overwrite = true })
    files.sync_parent = sync_parent
    assert(not ok and tostring(problem):find("injected overwritten index sync failure", 1, true))
    assert(replaced_index and replaced_index ~= bytes(index))
    check.tensor(sm.checkpoint.read_tensors(index).value, { 2 }, { 21, 22 }, 0)
    local snapshot = base .. ".snapshot.safetensors.index.json"
    files.with_file(snapshot, "wb", function(file) assert(file:write(replaced_index)) end)
    check.tensor(sm.checkpoint.read_tensors(snapshot).value, { 2 }, { 11, 12 }, 0)
    files.with_file(snapshot, "wb", function(file) assert(file:write(initial_index)) end)
    check.tensor(sm.checkpoint.read_tensors(snapshot, { mmap = true }).value, { 2 }, { 1, 2 }, 0)

    for _, stem in ipairs({ ":colon", "\\backslash", "\nnewline" }) do
        local invalid = base .. stem .. ".safetensors.index.json"
        check.fails("invalid Safetensors shard path", function()
            sm.checkpoint.write_tensors(invalid, initial)
        end)
        assert(not files.exists(invalid) and not files.exists(base .. stem .. "-00001-of-00001.safetensors"))
    end

    -- Exercise the index limit without allocating a full production-size header.
    local write_sharded = require("snowmoon.checkpoint.sharded").write
    local slot, label, size_limit = 0, nil, nil
    repeat
        slot = slot + 1
        label, size_limit = debug.getupvalue(write_sharded, slot)
    until label == "max_index" or label == nil
    assert(label == "max_index")
    local limited = base .. ".limit.safetensors.index.json"
    debug.setupvalue(write_sharded, slot, 32)
    ok, problem = pcall(sm.checkpoint.write_tensors, limited, initial)
    debug.setupvalue(write_sharded, slot, size_limit)
    assert(not ok and tostring(problem):find("Safetensors index exceeds size limit", 1, true))
    assert(not files.exists(limited) and not files.exists(base .. ".limit-00001-of-00001.safetensors"))

    local directory = index:match("^(.*/)")
    for _, contents in ipairs({ initial_index, replaced_index, bytes(index) }) do
        local shard = sm.json.decode(contents).weight_map.value
        assert(os.remove(directory .. shard))
    end
    assert(os.remove(index) and os.remove(snapshot))
end

local ok, problem = pcall(function()
    formats()
    models()
    named_reader()
    invalid_files()
    fp16_import()
    extended_import()
    mmap_reader()
    sharded_weights()
    sharded_writer()
    sharded_publication_boundaries()
end)
os.remove(path)
os.remove(copy)
os.remove(index_path)
assert(ok, problem)
print("PASS " .. device .. " Safetensors bits, strict model loading, explicit conversion, sharded read/write and resharding, and malformed headers")
