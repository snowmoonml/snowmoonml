-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local files = require("snowmoon.core.checkpoint_file")

local base = os.tmpname()
os.remove(base)
local function cleanup(paths)
    for _, path in ipairs(paths) do os.remove(path) end
end
local function read_bytes(path)
    return files.with_file(path, "rb", function(file) return file:read("*a") end)
end
local function write_bytes(path, data)
    files.with_file(path, "wb", function(file) return file:write(data) end)
end
local function encode_header(descr, shape, fortran)
    local tag = descr
    local shape_text = "()"
    if #shape > 0 then
        local parts = {}
        for index, extent in ipairs(shape) do parts[index] = tostring(extent) end
        shape_text = #shape == 1 and ("(" .. parts[1] .. ",)") or ("(" .. table.concat(parts, ", ") .. ")")
    end
    local header = "{'descr': '" .. tag .. "', 'fortran_order': " .. (fortran and "True" or "False")
        .. ", 'shape': " .. shape_text .. ", }"
    local padding = (64 - ((10 + #header + 1) % 64)) % 64
    header = header .. string.rep(" ", padding) .. "\n"
    return string.char(#header % 256, math.floor(#header / 256) % 256) .. header
end
local function make_npy(descr, shape, raw, version)
    local tag = descr
    local shape_text = shape
    if type(shape) ~= "string" then
        local parts = {}
        for index, extent in ipairs(shape) do parts[index] = tostring(extent) end
        shape_text = #shape == 1 and ("(" .. parts[1] .. ",)") or ("(" .. table.concat(parts, ", ") .. ")")
    end
    local header = "{'descr': '" .. tag .. "', 'fortran_order': False, 'shape': " .. shape_text .. ", }"
    local preamble = version == 2 and 12 or 10
    local padding = (64 - ((preamble + #header + 1) % 64)) % 64
    header = header .. string.rep(" ", padding) .. "\n"
    local prefix
    if version == 2 then
        local length = #header
        prefix = "\147NUMPY\2\0" .. string.char(length % 256, math.floor(length / 256) % 256,
            math.floor(length / 65536) % 256, math.floor(length / 16777216) % 256)
    else
        local length = #header
        prefix = "\147NUMPY\1\0" .. string.char(length % 256, math.floor(length / 256) % 256)
    end
    return prefix .. header .. raw
end
local function f32_bytes(values)
    local ffi = require("ffi")
    local parts = {}
    for index, value in ipairs(values) do
        local slot = ffi.new("float[1]", value)
        parts[index] = ffi.string(slot, 4)
    end
    return table.concat(parts)
end
local function swap_bytes(data, width)
    local parts = {}
    for index = 0, #data / width - 1 do
        parts[#parts + 1] = data:sub(index * width + 1, index * width + width):reverse()
    end
    return table.concat(parts)
end

local paths = {}
local ok, failure = pcall(function()
    local float_path = base .. ".f32.npy"
    paths[#paths + 1] = float_path
    local value = sm.tensor({ 1.5, -2.25, 0, 4, 7.25, -8.5 }, { 2, 3 })
    local returned = sm.data.npy.write(float_path, value)
    assert(returned:match("%.f32%.npy$"))
    local bytes = read_bytes(float_path)
    assert(bytes:sub(1, 8) == "\147NUMPY\1\0")
    local header_length = bytes:byte(9) + bytes:byte(10) * 256
    assert((10 + header_length) % 64 == 0)
    assert(bytes:find("'descr': '<f4'", 1, true) and bytes:find("'shape': (2, 3)", 1, true))
    local loaded = sm.data.npy.read(float_path)
    assert(loaded:dtype() == "float32" and table.concat(loaded:shape(), "x") == "2x3")
    check.tensor(loaded, { 2, 3 }, value:to_table({ flat = true }), 0)
    check.fails("already exists", function() sm.data.npy.write(float_path, value) end)
    assert(read_bytes(float_path) == bytes)
    local changed = sm.tensor({ 9, 8 }, { 2 })
    sm.data.npy.write(float_path, changed, { overwrite = true })
    check.tensor(sm.data.npy.read(float_path), { 2 }, { 9, 8 }, 0)
    check.fails("unknown npy write option", function()
        sm.data.npy.write(float_path, changed, { overwrite = true, extra = true })
    end)
    check.fails("overwrite must be a boolean", function()
        sm.data.npy.write(float_path, changed, { overwrite = 1 })
    end)
    check.fails("expected an NPY file path", function() sm.data.npy.read("") end)
    check.fails("expected an NPY file path", function() sm.data.npy.write("x\0y", changed) end)
    check.fails("cannot open NPY file", function() sm.data.npy.read(base .. ".missing.npy") end)

    local noncontiguous = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }):transpose(1, 2)
    local noncontiguous_path = base .. ".noncontiguous.npy"
    paths[#paths + 1] = noncontiguous_path
    sm.data.npy.write(noncontiguous_path, noncontiguous)
    check.tensor(sm.data.npy.read(noncontiguous_path), { 3, 2 },
        { 1, 4, 2, 5, 3, 6 }, 0)
    assert(table.concat(noncontiguous:shape(), "x") == "3x2")

    local float64_path = base .. ".f64.npy"
    paths[#paths + 1] = float64_path
    local callback = function(value) return value * 0.5 - 1 end
    sm.data.npy.write(float64_path, sm.tensor({ 1, 3, 5 }, { 3 }, { dtype = "float64" }))
    local float64 = sm.data.npy.read(float64_path)
    assert(float64:dtype() == "float64")
    check.tensor(float64, { 3 }, { 1, 3, 5 }, 0)
    local cast_float = sm.data.npy.read(float64_path, { dtype = "float32" })
    assert(cast_float:dtype() == "float32")
    check.tensor(cast_float, { 3 }, { 1, 3, 5 }, 0)
    local rounded = sm.data.npy.write(base .. ".half.npy",
        sm.tensor({ 0.5, -1.5 }, { 2 }, { dtype = "float16" }))
    paths[#paths + 1] = base .. ".half.npy"
    local half = sm.data.npy.read(rounded)
    assert(half:dtype() == "float32")
    check.tensor(half, { 2 }, { 0.5, -1.5 }, 1e-6)
    assert(sm.data.npy.read(rounded, { dtype = "float64" }):dtype() == "float64")
    check.fails("NPY cannot write bfloat16 tensors", function()
        sm.data.npy.write(base .. ".bf16.npy", sm.ones({ 2 }, { dtype = "bfloat16" }))
    end)

    for _, dtype in ipairs({ "int32", "int64", "bool" }) do
        local path = base .. "." .. dtype .. ".npy"
        paths[#paths + 1] = path
        local values = dtype == "bool" and "1x3x3" or "1x3x6"
        local tensor
        if dtype == "bool" then
            tensor = sm.tensor({ 1, 0, 1, 1 }, { 2, 2 }, { dtype = "bool" })
        elseif dtype == "int32" then
            tensor = sm.tensor({ -1, 0, 7, 123 }, { 2, 2 }, { dtype = dtype })
        else
            tensor = sm.tensor({ -1, 0, 7, 2 ^ 40 }, { 2, 2 }, { dtype = dtype })
        end
        sm.data.npy.write(path, tensor)
        local reloaded = sm.data.npy.read(path)
        assert(reloaded:dtype() == dtype)
        check.tensor(reloaded, { 2, 2 }, tensor:to_table({ flat = true }), 0)
        assert(values ~= nil)
    end

    -- Independent NumPy-style v1/v2 headers, widening descriptors, and scalar shape.
    local signed_path = base .. ".i1.npy"
    paths[#paths + 1] = signed_path
    write_bytes(signed_path, make_npy("<i1", { 4 }, string.char(0xff, 0x80, 0, 127)))
    local signed = sm.data.npy.read(signed_path)
    assert(signed:dtype() == "int32")
    check.tensor(signed, { 4 }, { -1, -128, 0, 127 }, 0)
    local unsigned_path = base .. ".u2.npy"
    paths[#paths + 1] = unsigned_path
    write_bytes(unsigned_path, make_npy("|u2", { 2 }, string.char(0xff, 0xff, 1, 0)))
    check.tensor(sm.data.npy.read(unsigned_path), { 2 }, { 65535, 1 }, 0)
    local uint_path = base .. ".u4.npy"
    paths[#paths + 1] = uint_path
    write_bytes(uint_path, make_npy("<u4", { 1 }, string.char(0xff, 0xff, 0xff, 0xff)))
    local widened = sm.data.npy.read(uint_path)
    assert(widened:dtype() == "int64")
    check.tensor(widened, { 1 }, { 4294967295 }, 0)
    local mmap_path = base .. ".mmap.npy"
    paths[#paths + 1] = mmap_path
    sm.data.npy.write(mmap_path, sm.tensor({ 1.5, -2.25, 4, 7.25 }, { 2, 2 }))
    local mmap_value, mmap_allocations = check.allocations(function() return sm.data.npy.read(mmap_path, { mmap = true }) end)
    assert(mmap_allocations == 0 and mmap_value:dtype() == "float32")
    check.tensor(mmap_value, { 2, 2 }, { 1.5, -2.25, 4, 7.25 }, 0)
    check.fails("read-only tensor storage", function() mmap_value:set_(99, 1, 1) end)
    local mmap_copy = sm.data.npy.read(mmap_path, { mmap = true, dtype = "float64" })
    assert(mmap_copy:dtype() == "float64")
    check.tensor(mmap_copy, { 2, 2 }, { 1.5, -2.25, 4, 7.25 }, 0)
    local copied_value = sm.data.npy.read(mmap_path, { mmap = false })
    copied_value:set_(99, 1, 1)
    assert(copied_value:get(1, 1) == 99)
    local default_value = sm.data.npy.read(mmap_path)
    default_value:set_(99, 1, 1)
    assert(default_value:get(1, 1) == 99)
    check.fails("mmap must be a boolean", function()
        sm.data.npy.read(mmap_path, { mmap = 1 })
    end)

    local gzip_path = base .. ".gzip.npy.gz"
    paths[#paths + 1] = gzip_path
    local gzip_value = sm.tensor({ 1.25, -3.5, 7, 9.75 }, { 2, 2 }, { dtype = "float64" })
    assert(sm.data.npy.write(gzip_path, gzip_value, { gzip = true }):match("%.gzip%.npy%.gz$") ~= nil)
    local gzip_probe = read_bytes(gzip_path)
    assert(gzip_probe:byte(1) == 31 and gzip_probe:byte(2) == 139, "NPY gzip output lacks gzip magic")
    local gzip_loaded = sm.data.npy.read(gzip_path)
    assert(gzip_loaded:dtype() == "float64")
    check.tensor(gzip_loaded, { 2, 2 }, { 1.25, -3.5, 7, 9.75 }, 0)
    local gzip_mmap = sm.data.npy.read(gzip_path, { mmap = true, dtype = "float32" })
    assert(gzip_mmap:dtype() == "float32")
    check.tensor(gzip_mmap, { 2, 2 }, { 1.25, -3.5, 7, 9.75 }, 1e-6)
    check.fails("already exists", function() sm.data.npy.write(gzip_path, gzip_value, { gzip = true }) end)
    check.fails("gzip must be a boolean", function()
        sm.data.npy.write(gzip_path, gzip_value, { gzip = 1, overwrite = true })
    end)
    sm.data.npy.write(gzip_path, sm.tensor({ 4 }, { 1 }), { gzip = true, overwrite = true })
    check.tensor(sm.data.npy.read(gzip_path), { 1 }, { 4 }, 0)
    local level_path = base .. ".level.npy.gz"
    paths[#paths + 1] = level_path
    sm.data.npy.write(level_path, sm.tensor({ 5, 6, 7 }, { 3 }), { gzip = true, compression_level = 1 })
    check.tensor(sm.data.npy.read(level_path), { 3 }, { 5, 6, 7 }, 0)
    check.fails("compression_level requires gzip=true", function()
        sm.data.npy.write(level_path, sm.tensor({ 1 }, { 1 }), { compression_level = 2, overwrite = true })
    end)
    check.fails("compression_level must be an exact integer from 0 through 9", function()
        sm.data.npy.write(level_path, sm.tensor({ 1 }, { 1 }), { gzip = true, compression_level = 10, overwrite = true })
    end)
    local truncated_gzip = base .. ".truncated.npy.gz"
    paths[#paths + 1] = truncated_gzip
    write_bytes(truncated_gzip, gzip_probe:sub(1, #gzip_probe - 4))
    check.fails("gzip", function() sm.data.npy.read(truncated_gzip) end)

    local large_shape_path = base .. ".large-shape.npy"
    paths[#paths + 1] = large_shape_path
    local large_shape = { 0 }
    for index = 2, 22000 do large_shape[index] = 1 end
    local large_tensor = sm.tensor({}, large_shape, { dtype = "float32" })
    sm.data.npy.write(large_shape_path, large_tensor)
    local large_bytes = read_bytes(large_shape_path)
    assert(large_bytes:byte(7) == 2 and large_bytes:byte(8) == 0, "large NPY header did not use version 2")
    local large_loaded = sm.data.npy.read(large_shape_path)
    assert(#large_loaded:shape() == 22000 and large_loaded:shape()[1] == 0
        and large_loaded:shape()[22000] == 1)

    local scalar_path = base .. ".scalar.npy"
    paths[#paths + 1] = scalar_path
    write_bytes(scalar_path, make_npy("<f4", {}, f32_bytes({ 3.25 })))
    local scalar = sm.data.npy.read(scalar_path)
    assert(#scalar:shape() == 0 and scalar:dtype() == "float32" and math.abs(scalar:item() - 3.25) < 1e-6)
    local vector_path = base .. ".vector.npy"
    paths[#paths + 1] = vector_path
    write_bytes(vector_path, make_npy("<f4", { 2 }, f32_bytes({ 1, 2 })))
    check.tensor(sm.data.npy.read(vector_path), { 2 }, { 1, 2 }, 0)
    local v2_path = base .. ".v2.npy"
    paths[#paths + 1] = v2_path
    write_bytes(v2_path, make_npy("<f4", { 2 }, f32_bytes({ 1, 2 }), 2))
    check.tensor(sm.data.npy.read(v2_path), { 2 }, { 1, 2 }, 0)
    for _, shape in ipairs({ "(,2,)", "(2,,)", "( 1 2, )", "(2)" }) do
        write_bytes(v2_path, make_npy("<f4", shape, f32_bytes({ 1, 2 })))
        check.fails("invalid NPY shape", function() sm.data.npy.read(v2_path) end)
    end
    local bool_v1_path = base .. ".bool-v1.npy"
    paths[#paths + 1] = bool_v1_path
    write_bytes(bool_v1_path, make_npy("|b1", { 2 }, string.char(0, 1)))
    local bool_v1 = sm.data.npy.read(bool_v1_path)
    assert(bool_v1:dtype() == "bool")
    check.tensor(bool_v1, { 2 }, { false, true }, 0)

    local function expect(data, fragment)
        local path = base .. ".invalid.npy"
        paths[#paths + 1] = path
        write_bytes(path, data)
        check.fails(fragment, function() sm.data.npy.read(path) end)
    end
    expect("\147NUMPY\1\0" .. string.char(10), "truncated NPY header length")
    expect("not", "truncated NPY file")
    expect("not-an-npy-file", "invalid NPY magic")
    expect("\147NUMPY\9\0", "unsupported NPY version")
    expect("\147NUMPY\1\1", "unsupported NPY version")
    local fortran_header = "{'descr': '<f4', 'fortran_order': True, 'shape': (2, 3), }"
    local fortran_padding = (64 - ((10 + #fortran_header + 1) % 64)) % 64
    fortran_header = fortran_header .. string.rep(" ", fortran_padding) .. "\n"
    local fortran_path = base .. ".fortran.npy"
    paths[#paths + 1] = fortran_path
    write_bytes(fortran_path, "\147NUMPY\1\0"
        .. string.char(#fortran_header % 256, math.floor(#fortran_header / 256))
        .. fortran_header .. f32_bytes({ 1, 4, 2, 5, 3, 6 }))
    check.tensor(sm.data.npy.read(fortran_path), { 2, 3 }, { 1, 2, 3, 4, 5, 6 }, 0)
    local big_path = base .. ".big.npy"
    paths[#paths + 1] = big_path
    write_bytes(big_path, make_npy(">f4", { 2 }, swap_bytes(f32_bytes({ 1.5, -2.5 }), 4)))
    check.tensor(sm.data.npy.read(big_path), { 2 }, { 1.5, -2.5 }, 0)
    local big_fortran_header = "{'descr': '>f4', 'fortran_order': True, 'shape': (2, 2), }"
    local big_padding = (64 - ((10 + #big_fortran_header + 1) % 64)) % 64
    big_fortran_header = big_fortran_header .. string.rep(" ", big_padding) .. "\n"
    local big_fortran_path = base .. ".big-fortran.npy"
    paths[#paths + 1] = big_fortran_path
    write_bytes(big_fortran_path, "\147NUMPY\1\0"
        .. string.char(#big_fortran_header % 256, math.floor(#big_fortran_header / 256))
        .. big_fortran_header .. swap_bytes(f32_bytes({ 1, 3, 2, 4 }), 4))
    check.tensor(sm.data.npy.read(big_fortran_path), { 2, 2 }, { 1, 2, 3, 4 }, 0)
    expect(make_npy("<u8", { 1 }, string.rep("\0", 8)), "unsupported NPY dtype descriptor")
    expect(make_npy("<f4", { 2 }, f32_bytes({ 1 })), "NPY file size does not match shape")
    expect(make_npy("<f4", { 1 }, f32_bytes({ 1 }) .. "x"), "NPY file size does not match shape")
    local bad_header_path = base .. ".bad-header.npy"
    paths[#paths + 1] = bad_header_path
    write_bytes(bad_header_path, "\147NUMPY\1\0" .. string.char(4, 0) .. "oops")
    check.fails("invalid NPY header", function() sm.data.npy.read(bad_header_path) end)
    local short_header_path = base .. ".short-header.npy"
    paths[#paths + 1] = short_header_path
    write_bytes(short_header_path, "\147NUMPY\1\0" .. string.char(200, 0) .. "tiny")
    check.fails("truncated NPY header", function() sm.data.npy.read(short_header_path) end)
    local unknown_path = base .. ".unknown-header.npy"
    paths[#paths + 1] = unknown_path
    local unknown = "{'descr': '<f4', 'fortran_order': False, 'shape': (1,), 'extra': True, }\n"
    write_bytes(unknown_path, "\147NUMPY\1\0" .. string.char(#unknown % 256, math.floor(#unknown / 256))
        .. unknown .. f32_bytes({ 1 }))
    check.fails("unknown NPY header key", function() sm.data.npy.read(unknown_path) end)
    check.fails("unknown npy read option", function() sm.data.npy.read(float_path, { extra = 1 }) end)
    check.fails("npy read options must be a table", function() sm.data.npy.read(float_path, 1) end)

    local npz_path = base .. ".archive.npz"
    paths[#paths + 1] = npz_path
    local npz_values = {
        alpha = sm.tensor({ 1.5, -2.5, 3.25 }, { 3 }),
        ints = sm.tensor({ 1, -2, 3, 4 }, { 2, 2 }, { dtype = "int32" }),
        mask = sm.tensor({ true, false, true }, { 3 }, { dtype = "bool" }),
    }
    assert(sm.data.npy.write_npz(npz_path, npz_values):match("%.archive%.npz$") ~= nil)
    local archive = sm.data.npy.read_npz(npz_path)
    check.tensor(archive.alpha, { 3 }, { 1.5, -2.5, 3.25 }, 0)
    check.tensor(archive.ints, { 2, 2 }, { 1, -2, 3, 4 }, 0)
    check.tensor(archive.mask, { 3 }, { true, false, true }, 0)
    local converted = sm.data.npy.read_npz(npz_path, { dtype = "float64" })
    assert(converted.ints:dtype() == "float64" and converted.mask:dtype() == "float64")
    local picked = sm.data.npy.read_npz(npz_path, { names = { "ints" }, dtype = "float64", max_bytes = 160 })
    assert(picked.alpha == nil and picked.mask == nil and picked.ints:dtype() == "float64")
    check.tensor(picked.ints, { 2, 2 }, { 1, -2, 3, 4 }, 0)
    assert(next(sm.data.npy.read_npz(npz_path, { names = {}, max_bytes = 0 })) == nil)
    check.fails("exceed max_bytes", function() sm.data.npy.read_npz(npz_path, { max_bytes = 160 }) end)
    check.fails("NPZ entry not found: missing", function() sm.data.npy.read_npz(npz_path, { names = { "missing" } }) end)
    check.fails("duplicate npz read name", function() sm.data.npy.read_npz(npz_path, { names = { "ints", "ints" } }) end)
    check.fails("names must be a dense array", function() sm.data.npy.read_npz(npz_path, { names = { [2] = "ints" } }) end)
    check.fails("max_bytes must be a non-negative exact integer", function()
        sm.data.npy.read_npz(npz_path, { max_bytes = 10.5 })
    end)
    check.fails("already exists", function() sm.data.npy.write_npz(npz_path, npz_values) end)
    sm.data.npy.write_npz(npz_path, { only = sm.tensor({ 7 }, { 1 }) }, { overwrite = true })
    check.tensor(sm.data.npy.read_npz(npz_path).only, { 1 }, { 7 }, 0)
    check.fails("unknown npz write option", function()
        sm.data.npy.write_npz(npz_path, {}, { extra = true })
    end)
    local before_invalid_write = read_bytes(npz_path)
    check.fails("NPZ cannot write bfloat16 tensors", function()
        sm.data.npy.write_npz(npz_path, { a = sm.ones({ 1 }), bad = sm.ones({ 1 }, { dtype = "bfloat16" }) },
            { overwrite = true })
    end)
    assert(read_bytes(npz_path) == before_invalid_write, "failed NPZ streaming write replaced the previous archive")
    check.fails("values must be a plain table", function()
        sm.data.npy.write_npz(npz_path, "not a table", { overwrite = true })
    end)
    check.fails("names must be nonempty strings", function()
        sm.data.npy.write_npz(npz_path, { { 1 } }, { overwrite = true })
    end)
    check.fails("unknown npz read option", function()
        sm.data.npy.read_npz(npz_path, { mmap = true })
    end)
    local npz_crc_path = base .. ".crc.npz"
    paths[#paths + 1] = npz_crc_path
    sm.data.npy.write_npz(npz_crc_path, { a = sm.tensor({ 1 }, { 1 }), b = sm.tensor({ 2 }, { 1 }) })
    local raw_npz = read_bytes(npz_crc_path)
    local function replace(position, bytes)
        write_bytes(npz_crc_path, raw_npz:sub(1, position - 1) .. bytes .. raw_npz:sub(position + #bytes))
    end
    replace(36, "X")
    check.fails("CRC mismatch", function() sm.data.npy.read_npz(npz_crc_path) end)
    check.tensor(sm.data.npy.read_npz(npz_crc_path, { names = { "b" } }).b, { 1 }, { 2 }, 0)
    replace(31, "z")
    check.fails("local name differs", function() sm.data.npy.read_npz(npz_crc_path, { names = { "b" } }) end)
    replace(9, "\8")
    check.fails("local method or flags differ", function() sm.data.npy.read_npz(npz_crc_path) end)
    local directory = assert(raw_npz:find("PK\1\2", 1, true))
    replace(directory + 42, "\255\255\255\127")
    check.fails("truncated NPZ local header", function() sm.data.npy.read_npz(npz_crc_path) end)
    local comment = "Archive comment PK\5\6" .. string.rep("\0", 18)
    write_bytes(npz_crc_path, raw_npz:sub(1, -3) .. string.char(#comment, 0) .. comment)
    check.tensor(sm.data.npy.read_npz(npz_crc_path).a, { 1 }, { 1 }, 0)
    sm.data.npy.write_npz(npz_crc_path, { a = sm.tensor({ 1 }, { 1 }) }, { overwrite = true })
    local single = read_bytes(npz_crc_path)
    local start = assert(single:find("PK\1\2", 1, true))
    local footer = #single - 21
    local function le32(value)
        return string.char(value % 256, math.floor(value / 256) % 256,
            math.floor(value / 65536) % 256, math.floor(value / 16777216))
    end
    local descriptor = single:sub(15, 26)
    for _, signature in ipairs({ "", "PK\7\8" }) do
        local note = signature .. descriptor
        local local_data = single:sub(1, 6) .. "\8\0" .. single:sub(9, 14) .. string.rep("\0", 12)
            .. single:sub(27, start - 1)
        local central = single:sub(start, start + 7) .. "\8\0" .. single:sub(start + 10, footer - 1)
        local eocd = single:sub(footer, footer + 15) .. le32(start - 1 + #note) .. single:sub(footer + 20)
        write_bytes(npz_crc_path, local_data .. note .. central .. eocd)
        check.tensor(sm.data.npy.read_npz(npz_crc_path).a, { 1 }, { 1 }, 0)
        write_bytes(npz_crc_path, local_data .. signature .. "X" .. descriptor:sub(2) .. central .. eocd)
        check.fails("invalid NPZ data descriptor", function() sm.data.npy.read_npz(npz_crc_path) end)
    end
    local compressed_npz = base .. ".compressed.npz"
    paths[#paths + 1] = compressed_npz
    local compressed_values = {
        alpha = sm.tensor({ 1.5, -2.5, 3.25 }, { 3 }),
        ints = sm.tensor({ 1, -2, 3, 4 }, { 2, 2 }, { dtype = "int32" }),
    }
    sm.data.npy.write_npz(compressed_npz, compressed_values, { compressed = true })
    local compressed_archive = sm.data.npy.read_npz(compressed_npz)
    check.tensor(compressed_archive.alpha, { 3 }, { 1.5, -2.5, 3.25 }, 0)
    check.tensor(compressed_archive.ints, { 2, 2 }, { 1, -2, 3, 4 }, 0)
    check.fails("compressed must be a boolean", function()
        sm.data.npy.write_npz(compressed_npz, compressed_values, { compressed = 1, overwrite = true })
    end)
    check.fails("already exists", function()
        sm.data.npy.write_npz(compressed_npz, compressed_values, { compressed = true })
    end)
    local reproducible = read_bytes(compressed_npz)
    sm.data.npy.write_npz(compressed_npz, compressed_values, { compressed = true, overwrite = true })
    assert(read_bytes(compressed_npz) == reproducible, "NPZ compressed bytes changed between identical writes")
    local large = sm.full({ 70000 }, 3.5)
    sm.data.npy.write_npz(compressed_npz, { ["café"] = large }, { compressed = true, overwrite = true })
    local unicode = sm.data.npy.read_npz(compressed_npz, { names = { "café" } })["café"]
    assert(unicode:shape()[1] == 70000 and unicode:get(70000) == 3.5)
    local gzip = require("snowmoon.data.gzip")
    local expanded = string.rep("bounded deflate", 10000)
    local deflated = gzip.deflate_raw(expanded)
    assert(gzip.inflate_raw(deflated, #expanded) == expanded)
    check.fails("output exceeds declared size", function() gzip.inflate_raw(deflated, #expanded - 1) end)
    check.fails("invalid raw deflate stream", function() gzip.inflate_raw(deflated, #expanded + 1) end)
    check.fails("invalid raw deflate stream", function() gzip.inflate_raw(deflated .. "X", #expanded) end)
    local fortran_out = base .. ".fortran-out.npy"
    paths[#paths + 1] = fortran_out
    local fortran_value = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
    sm.data.npy.write(fortran_out, fortran_value, { fortran_order = true })
    local fortran_raw = read_bytes(fortran_out)
    assert(fortran_raw:find("'fortran_order': True", 1, true) ~= nil)
    check.tensor(sm.data.npy.read(fortran_out), { 2, 3 }, { 1, 2, 3, 4, 5, 6 }, 0)
    local big_out = base .. ".big-out.npy"
    paths[#paths + 1] = big_out
    local big_value = sm.tensor({ 1.5, -2.5, 3.25, 4 }, { 2, 2 }, { dtype = "float64" })
    sm.data.npy.write(big_out, big_value, { byte_order = "big" })
    local big_raw = read_bytes(big_out)
    assert(big_raw:find("'descr': '>f8'", 1, true) ~= nil)
    check.tensor(sm.data.npy.read(big_out), { 2, 2 }, { 1.5, -2.5, 3.25, 4 }, 0)
    local both_out = base .. ".both-out.npy"
    paths[#paths + 1] = both_out
    sm.data.npy.write(both_out, fortran_value, { fortran_order = true, byte_order = "big" })
    assert((sm.data.npy.read(both_out) - fortran_value):abs():max():get() == 0)
    local bool_big = base .. ".bool-big.npy"
    paths[#paths + 1] = bool_big
    sm.data.npy.write(bool_big, sm.tensor({ true, false }, { 2 }, { dtype = "bool" }), { byte_order = "big" })
    check.tensor(sm.data.npy.read(bool_big), { 2 }, { true, false }, 0)
    check.fails("npy write fortran_order must be a boolean", function()
        sm.data.npy.write(both_out, fortran_value, { fortran_order = 1, overwrite = true })
    end)
    check.fails("npy write byte_order must be little or big", function()
        sm.data.npy.write(both_out, fortran_value, { byte_order = "middle", overwrite = true })
    end)

    local commented_npz = base .. ".commented.npz"
    paths[#paths + 1] = commented_npz
    local expected_comment = "archive comment PK\5\6" .. string.rep("\0", 18)
    sm.data.npy.write_npz(commented_npz, { value = fortran_value }, { comment = expected_comment })
    local commented_raw = read_bytes(commented_npz)
    assert(commented_raw:sub(-#expected_comment) == expected_comment)
    check.tensor(sm.data.npy.read_npz(commented_npz).value, { 2, 3 }, { 1, 2, 3, 4, 5, 6 }, 0)
    local comment_loaded, comment_text = sm.data.npy.read_npz(commented_npz, { with_comment = true })
    assert(comment_text == expected_comment and comment_loaded.value:numel() == 6)
    check.fails("with_comment must be a boolean", function()
        sm.data.npy.read_npz(commented_npz, { with_comment = 1 })
    end)
    check.fails("comment must be a string up to 65535 bytes", function()
        sm.data.npy.write_npz(commented_npz, { value = fortran_value },
            { comment = 1, overwrite = true })
    end)
    local encoded_npz = base .. ".encoded.npz"
    paths[#paths + 1] = encoded_npz
    sm.data.npy.write_npz(encoded_npz, { value = fortran_value },
        { compressed = true, compression_level = 9, fortran_order = true, byte_order = "big" })
    local encoded_loaded = sm.data.npy.read_npz(encoded_npz)
    check.tensor(encoded_loaded.value, { 2, 3 }, { 1, 2, 3, 4, 5, 6 }, 0)
    check.fails("compression_level must be an exact integer from 0 through 9", function()
        sm.data.npy.write_npz(encoded_npz, { value = fortran_value },
            { compressed = true, compression_level = 10, overwrite = true })
    end)
    check.fails("compression_level requires compressed=true", function()
        sm.data.npy.write_npz(encoded_npz, { value = fortran_value },
            { compression_level = 2, overwrite = true })
    end)
    check.fails("npz write fortran_order must be a boolean", function()
        sm.data.npy.write_npz(encoded_npz, { value = fortran_value },
            { fortran_order = 1, overwrite = true })
    end)
    check.fails("npz write byte_order must be little or big", function()
        sm.data.npy.write_npz(encoded_npz, { value = fortran_value },
            { byte_order = "network", overwrite = true })
    end)
    assert(callback(2) == 0)
end)
cleanup(paths)
if not ok then error(failure, 0) end

print("PASS sm.data.npy read/write v1-v2, gzip, big-endian/Fortran, NPZ, compressed NPZ, encoding options, dtype mappings, shape/contiguity, validation, atomic overwrite")
