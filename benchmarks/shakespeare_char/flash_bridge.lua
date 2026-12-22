-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")
local tape = require("snowmoon.autograd.tape")
local layout = require("snowmoon.core.layout")

ffi.cdef[[
typedef struct { float *data; int64_t strides[4]; } sm_flash_input;
const char *snowmoon_flash_error(void);
int snowmoon_flash_forward(const sm_flash_input *inputs, const int64_t *sizes, double scale,
                           float *output, int track, void **saved);
int snowmoon_flash_backward(void *saved, const sm_flash_input *gradient, float **outputs);
void snowmoon_flash_release(void *saved);
int64_t snowmoon_flash_reserved(void);
int snowmoon_flash_trim(void);
]]

local function describe(descriptor, state)
    descriptor.data = state.buffer.data + state.offset
    for axis, stride in ipairs(state.strides) do descriptor.strides[axis - 1] = stride end
end

return function(path)
    local library = ffi.load(path)
    local bridge = { forwards = 0, backwards = 0 }
    local function assert_success(status)
        if status ~= 0 then error(ffi.string(library.snowmoon_flash_error()), 0) end
    end

    registry.define{
        name = "benchmark_flash_attention", arity = 3, parameters = 2, internal = true,
        save_inputs = { 1, 2, 3 },
        shape = function(inputs, scale, track)
            local dims = inputs[1].shape
            assert(#dims == 4 and dims[4] == 64 and inputs[1].count > 0,
                "Flash experiment expects nonempty batch, heads, time, and head width 64")
            for _, input in ipairs(inputs) do
                assert(layout.same_shape(dims, input.shape), "Flash experiment expects matching Q, K, and V")
            end
            return { shape = dims, scale = scale, track = track }
        end,
        forward = { cuda = function(output, plan, inputs)
            local descriptors = ffi.new("sm_flash_input[3]")
            for i = 1, 3 do describe(descriptors[i - 1], inputs[i]) end
            local size = ffi.new("int64_t[4]", plan.shape)
            local saved = ffi.new("void *[1]")
            assert_success(library.snowmoon_flash_forward(descriptors, size, plan.scale, output.buffer.data,
                plan.track and 1 or 0, saved))
            if saved[0] ~= nil then plan.saved = ffi.gc(saved[0], library.snowmoon_flash_release) end
            bridge.forwards = bridge.forwards + 1
        end },
        backward = function(gradient, node)
            local descriptor = ffi.new("sm_flash_input[1]")
            describe(descriptor[0], tensor.state(gradient))
            local outputs, pointers = {}, ffi.new("float *[3]")
            for i = 1, 3 do
                outputs[i] = tensor.empty(node.plan.shape, "cuda", "float32")
                pointers[i - 1] = tensor.state(outputs[i]).buffer.data
            end
            assert_success(library.snowmoon_flash_backward(node.plan.saved, descriptor, pointers))
            bridge.backwards = bridge.backwards + 1
            return unpack(outputs)
        end,
    }

    function bridge.attention(query, key, value, _, divisor, dropout)
        assert(not dropout, "the tiled attention experiment requires dropout to be disabled")
        local track = tape.recording() and (tape.requires_grad(query) or tape.requires_grad(key) or tape.requires_grad(value))
        return registry.call("benchmark_flash_attention", query, key, value, 1 / divisor, track)
    end

    function bridge.install()
        local name = "examples.tiny_gpt.shakespeare_char_model"
        local make_model = require(name)
        package.loaded[name] = function(...)
            local model = make_model(...)
            for _, block in ipairs(model.blocks) do
                local eager = block.attention._scaled_attention
                block.attention._scaled_attention = function(...)
                    if tape.recording() then return bridge.attention(...) end
                    return eager(...)
                end
            end
            return model
        end
    end

    function bridge.report()
        local snowmoon_bytes = sm.memory.stats().reserved_bytes
        local native_bytes = tonumber(library.snowmoon_flash_reserved())
        print(("Bridge | %d forward | %d backward | Snowmoon reserved %d | LibTorch reserved %d | combined %d")
            :format(bridge.forwards, bridge.backwards, snowmoon_bytes, native_bytes, snowmoon_bytes + native_bytes))
    end

    function bridge.trim()
        assert_success(library.snowmoon_flash_trim())
    end

    return bridge
end
