-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local context = {}
local active = setmetatable({}, { __mode = "k" })
local methods = {}
local metatable = { __index = methods, __metatable = "snowmoon operator context" }
local const_pointer = {
    float32 = ffi.typeof("const float *"), bfloat16 = ffi.typeof("const uint16_t *"),
    int32 = ffi.typeof("const int32_t *"), int64 = ffi.typeof("const int64_t *"),
}

local function access(self)
    return assert(active[self], "operator context is no longer active")
end

function context.open(device, default_dtype, readable, writable, kernels, compiled)
    local handle = setmetatable({}, metatable)
    active[handle] = { device = device, default_dtype = default_dtype, readable = readable, writable = writable,
        kernels = kernels, compiled = compiled, native_writes = {} }
    return handle
end

function context.close(handle)
    active[handle] = nil
end

function methods:empty(shape, name)
    local ctx = access(self)
    layout.dense_length(shape, "operator output shape")
    local value = tensor.empty(layout.copy(shape), ctx.device, name == nil and ctx.default_dtype or name)
    local buffer = tensor.state(value).buffer
    ctx.readable[buffer], ctx.writable[buffer] = true, true
    return value
end

local function pointer_type(state, pointer)
    if state.count == 0 then return ffi.cast(pointer, nil) end
    -- The owning tensors are kept live by the callback arguments and context.
    return ffi.cast(pointer, state.buffer.data + state.offset)
end

function methods:read(value)
    local ctx, state = access(self), tensor.state(value)
    assert(state and ctx.readable[state.buffer], "operator can only read its inputs and context allocations")
    return pointer_type(state, const_pointer[state.buffer.dtype])
end

function methods:write(value)
    local ctx, state = access(self), tensor.state(value)
    assert(state and ctx.writable[state.buffer], "operator write requires a declared mutation or context allocation")
    tape.assert_writes_allowed(value)
    tensor.assert_writable(state)
    if state.count > 0 and not ctx.native_writes[state.buffer] then
        -- Record the potential write before handing out the pointer, even if the callback subsequently fails.
        tensor.bump(state)
        ctx.native_writes[state.buffer] = true
    end
    return pointer_type(state, dtype.resolve(state.buffer.dtype).pointer)
end

function methods:launch_cuda(name, count, arguments)
    local ctx = access(self)
    assert(ctx.device == "cuda", "CUDA kernels require a CUDA operator implementation")
    local source = assert(ctx.kernels[name], "operator has no CUDA kernel named " .. tostring(name))
    assert(type(count) == "number" and count >= 0 and count < 2^53 and count % 1 == 0,
        "CUDA kernel work count must be a non-negative integer")
    assert(type(arguments) == "cdata" and tostring(ffi.typeof(arguments)):match("^ctype<struct .+ %[1%]>$"),
        "CUDA kernel arguments must be a one-element FFI struct array")
    if count == 0 then return end
    local enqueue = ctx.compiled[source]
    if not enqueue then
        enqueue = compiler.specialized_enqueue(source)
        ctx.compiled[source] = enqueue
    end
    enqueue(name, count, arguments, nil, ctx.readable)
end

return context
