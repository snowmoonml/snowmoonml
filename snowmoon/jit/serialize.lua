-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local device_module = require("snowmoon.core.device")
local dtype = require("snowmoon.core.dtype")
local ffi = require("ffi")
local execute = require("snowmoon.jit.execute")
local fusion = require("snowmoon.jit.fusion")
local json = require("snowmoon.core.json")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local prng = require("snowmoon.core.prng")
local registry = require("snowmoon.jit.registry")
local replay_guard = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")
local ops = require("snowmoon.ops.registry")

local serialize = {}
local format_name = "snowmoon-jit-trace-v1"
local max_depth = 64

local function exact_integer(value, label, minimum)
    assert(type(value) == "number" and value >= minimum and value < 2^53 and value % 1 == 0,
        label .. " must be an exact integer >= " .. minimum)
    return value
end

local copy_array

local function constant_span(shape, strides, count)
    assert(#shape == #strides, "JIT trace constant shape and strides must match rank")
    local low, high = 0, 0
    for axis, stride in ipairs(strides) do
        assert(math.abs(stride) < 2^53 and stride % 1 == 0, "JIT trace constant stride must be an exact integer")
        if count > 0 then
            local displacement = (shape[axis] - 1) * stride
            low, high = low + math.min(0, displacement), high + math.max(0, displacement)
        end
    end
    if count == 0 then return 0, 0 end
    local span = high - low + 1
    assert(span < 2^53, "JIT trace constant storage exceeds exact integer range")
    return span, -low
end

local function require_stateless(name)
    assert(name ~= "update_buffer" and name ~= "batch_norm_training",
        "JIT trace serialization does not support stateful module buffer updates")
end

local function hex_encode(value)
    if #value == 0 then return "" end
    return (value:gsub(".", function(character) return string.format("%02x", character:byte()) end))
end

local function hex_decode(value)
    assert(type(value) == "string" and #value % 2 == 0 and (value == "" or value:match("^[0-9a-fA-F]+$")),
        "JIT trace constant data must be an even-length hexadecimal string")
    local count = #value / 2
    local data = ffi.new("uint8_t[?]", count)
    for index = 0, count - 1 do
        data[index] = tonumber(value:sub(2 * index + 1, 2 * index + 2), 16)
    end
    return data, count
end

local function encode_tensor(value)
    local state = assert(tensor.state(value), "JIT trace constant must be a tensor")
    local format = assert(dtype.resolve(state.buffer.dtype), "JIT trace constant has an unsupported dtype")
    local contiguous = layout.contiguous(state.shape)
    local strides, span, offset = nil, state.count, 0
    if not layout.same_shape(contiguous, state.strides) then
        strides = copy_array(state.strides, "JIT trace constant strides")
        span, offset = constant_span(state.shape, strides, state.count)
    end
    local host = value:detach()
    if host:device() ~= "cpu" then host = host:to("cpu") end
    if not layout.is_contiguous(tensor.state(host)) then host = host:contiguous() end
    local source = tensor.state(host)
    local bytes = span * format.bytes
    assert(bytes < 2^53, "JIT trace constant byte length exceeds exact integer range")
    local data = ""
    if bytes > 0 then
        local pointer = ffi.cast("const uint8_t *", source.buffer.data + source.offset)
        if not layout.is_contiguous(state) then
            -- Pack only the view's elements, leaving holes zeroed.
            local packed = ffi.new("uint8_t[?]", bytes)
            for item = 0, state.count - 1 do
                local index = layout.offset(item, state.shape, strides, offset)
                ffi.copy(packed + index * format.bytes, pointer + item * format.bytes, format.bytes)
            end
            data = hex_encode(ffi.string(packed, bytes))
        else
            data = hex_encode(ffi.string(pointer, bytes))
        end
    end
    return { dtype = state.buffer.dtype, device = state.buffer.device,
        shape = copy_array(state.shape, "JIT trace constant shape"), strides = strides, data = data }
end

local function decode_tensor(wire, index)
    assert(type(wire) == "table", "JIT trace constant is malformed at constant " .. index)
    for key in pairs(wire) do
        assert(key == "dtype" or key == "device" or key == "shape" or key == "strides" or key == "data",
            "unexpected JIT trace constant field: " .. tostring(key))
    end
    assert(type(wire.dtype) == "string" and wire.dtype ~= "", "JIT trace constant dtype is invalid")
    local ok, format = pcall(dtype.resolve, wire.dtype)
    assert(ok, "JIT trace constant dtype is unsupported: " .. tostring(wire.dtype))
    assert(type(wire.device) == "string" and wire.device ~= "", "JIT trace constant device is invalid")
    local target_ok, target = pcall(device_module.normalize, wire.device)
    assert(target_ok, "JIT trace constant device is unsupported: " .. tostring(wire.device))
    local shape = copy_array(wire.shape, "JIT trace constant shape")
    local strides, count = layout.contiguous(shape)
    local span, offset = count, 0
    if wire.strides ~= nil then
        strides = copy_array(wire.strides, "JIT trace constant strides")
        span, offset = constant_span(shape, strides, count)
    end
    local data, bytes = hex_decode(wire.data)
    assert(bytes == span * format.bytes, "JIT trace constant byte length does not match its layout and dtype")
    local value = tensor.empty({ span }, "cpu", format.name)
    local state = tensor.state(value)
    if count > 0 then
        ffi.copy(state.buffer.data, data, bytes)
    end
    if target ~= "cpu" then value = value:to(target) end
    state = tensor.state(value)
    state.buffer.readonly = true
    return tensor.alias(state, shape, strides, offset, count)
end

local function copy_arg(value, depth)
    if value == nil then return json.null end
    if prng.is_key(value) then
        assert(not prng.is_symbolic_key(value), "JIT trace cannot serialize a symbolic random key")
        local low, high = prng.key_words(value)
        return { __snowmoon_random_key = { low = low, high = high } }
    end
    if ffi.istype("uint64_t", value) then
        return { __snowmoon_uint64 = { low = tonumber(ffi.cast("uint32_t", value)),
            high = tonumber(value / 4294967296ULL) } }
    end
    local kind = type(value)
    if kind == "boolean" or kind == "string" then return value end
    if kind == "number" then
        if value ~= value then return { __snowmoon_special_number = "nan" } end
        if value == math.huge then return { __snowmoon_special_number = "inf" } end
        if value == -math.huge then return { __snowmoon_special_number = "-inf" } end
        return value
    end
    assert(kind == "table", "JIT trace contains a non-serializable argument type: " .. kind)
    assert(depth < max_depth, "JIT trace argument nesting exceeds max depth")
    local meta = getmetatable(value)
    assert(meta == nil or meta == json.array or meta == json.object,
        "JIT trace contains an unsupported table argument")
    local result = {}
    for key, item in pairs(value) do
        if type(key) == "number" then
            assert(key >= 1 and key < 2^53 and key % 1 == 0, "JIT trace array keys must be positive integers")
            result[key] = copy_arg(item, depth + 1)
        else
            assert(type(key) == "string", "JIT trace object keys must be strings")
            result[key] = copy_arg(item, depth + 1)
        end
    end
    return result
end

copy_array = function(values, label)
    layout.dense_length(values, label)
    local result = {}
    for index, value in ipairs(values) do
        assert(type(value) == "number" and value == value and value ~= math.huge and value ~= -math.huge,
            label .. " entries must be finite numbers")
        result[index] = value
    end
    return result
end

function serialize.export(compiled)
    capture.require_eager("exporting a JIT trace")
    replay_guard.reject("exporting a JIT trace")
    assert(type(compiled) == "function", "sm.jit_export expects a compiled function")
    local info = registry[compiled]
    assert(info, "sm.jit_export expects a function returned by sm.jit")
    assert(info.last, "JIT trace has no captured graph; call the compiled function before exporting")
    local graph, descriptors = info.last.graph, info.last.inputs
    local user_count = info.last.user_count or #descriptors
    assert(type(user_count) == "number" and user_count >= 0 and user_count <= #descriptors,
        "JIT trace input metadata is malformed")
    local state_count = #descriptors - user_count
    local state_tensors = info.last.state_tensors or {}
    assert(#state_tensors == state_count, "JIT trace module state metadata is malformed")
    for index = user_count + 1, #descriptors do
        assert(descriptors[index].alias > user_count,
            "JIT trace user inputs alias module state; call the compiled module with distinct inputs before exporting")
    end
    for _, node in ipairs(graph.nodes) do
        assert(node.extension == nil, "JIT trace serialization does not support extension nodes")
        require_stateless(node.name)
    end
    local constants, constant_slots = {}, {}
    local function map_slot(slot)
        if slot == nil or slot == 0 then return slot end
        if slot <= user_count then return slot end
        if slot <= #descriptors then
            if not constant_slots[slot] then
                constants[#constants + 1] = encode_tensor(state_tensors[slot - user_count])
                constant_slots[slot] = -#constants
            end
            return constant_slots[slot]
        end
        return slot - state_count
    end
    local inputs = {}
    for index = 1, user_count do
        local descriptor = descriptors[index]
        if descriptor.kind == "tensor" then
            inputs[index] = { kind = "tensor", device = descriptor.device, dtype = descriptor.dtype,
                shape = copy_array(descriptor.shape, "JIT trace input shape"),
                strides = copy_array(descriptor.strides, "JIT trace input strides"), alias = descriptor.alias }
        else
            inputs[index] = { kind = "key", alias = descriptor.alias }
        end
    end
    local nodes = {}
    for index, node in ipairs(graph.nodes) do
        assert(type(node.name) == "string" and node.name ~= "", "JIT trace node name must be nonempty")
        local refs = {}
        for slot = 1, node.count do refs[slot] = map_slot(node.refs[slot]) or 0 end
        local args = {}
        for slot = 1, node.count do args[slot] = copy_arg(node.args[slot], 0) end
        local wire = { name = node.name, count = node.count, refs = refs, args = args }
        if node.shape ~= nil then
            wire.shape = copy_array(node.shape, "JIT trace node shape")
            wire.device, wire.dtype = assert(node.device), assert(node.dtype)
            if node.pointwise then wire.pointwise = true end
        end
        nodes[index] = wire
    end
    local outputs = {}
    for index, slot in ipairs(graph.outputs) do
        outputs[index] = map_slot(slot)
    end
    local root = { format = format_name, inputs = inputs, outputs = outputs, nodes = nodes }
    if #constants > 0 then root.constants = constants end
    return json.encode(root)
end

local function restore_words(value, tag)
    for field in pairs(value) do
        assert(field == tag, "unexpected JIT trace integer argument field: " .. tostring(field))
    end
    local words = value[tag]
    assert(type(words) == "table", "JIT trace integer words are malformed")
    for field in pairs(words) do
        assert(field == "low" or field == "high", "unexpected JIT trace integer word field: " .. tostring(field))
    end
    local low = exact_integer(words.low, "JIT trace low word", 0)
    local high = exact_integer(words.high, "JIT trace high word", 0)
    assert(low < 2^32 and high < 2^32, "JIT trace integer words must fit uint32")
    return low, high
end

local function restore_arg(value)
    if value == json.null then return nil end
    local kind = type(value)
    if kind == "boolean" or kind == "string" or kind == "number" then return value end
    assert(kind == "table", "JIT trace argument is malformed")
    if value.__snowmoon_special_number ~= nil then
        local kind_name = value.__snowmoon_special_number
        for field in pairs(value) do
            assert(field == "__snowmoon_special_number",
                "unexpected JIT trace special-number argument field: " .. tostring(field))
        end
        if kind_name == "nan" then return 0 / 0 end
        if kind_name == "inf" then return math.huge end
        if kind_name == "-inf" then return -math.huge end
        error("invalid JIT trace special-number value: " .. tostring(kind_name), 2)
    end
    if value.__snowmoon_random_key ~= nil then return prng.key_from_words(restore_words(value, "__snowmoon_random_key")) end
    if value.__snowmoon_uint64 ~= nil then return prng.counter(restore_words(value, "__snowmoon_uint64")) end
    local result, numeric, string_key = {}, false, false
    for key, item in pairs(value) do
        if type(key) == "number" then
            numeric = true
            assert(key >= 1 and key < 2^53 and key % 1 == 0, "JIT trace argument array key is invalid")
        elseif type(key) == "string" then
            string_key = true
        else
            error("JIT trace argument table key is invalid", 0)
        end
        result[key] = restore_arg(item)
    end
    assert(not (numeric and string_key), "JIT trace argument mixes array and object keys")
    return result
end

local function validate_descriptor(descriptor, index)
    assert(type(descriptor) == "table", "JIT trace input descriptor is malformed")
    if descriptor.kind == "key" then
        for key in pairs(descriptor) do
            assert(key == "kind" or key == "alias", "unexpected JIT trace key input field: " .. tostring(key))
        end
        return descriptor
    end
    assert(descriptor.kind == "tensor", "JIT trace input kind is invalid at input " .. index)
    for key in pairs(descriptor) do
        assert(key == "kind" or key == "device" or key == "dtype" or key == "shape" or key == "strides"
            or key == "alias",
            "unexpected JIT trace tensor input field: " .. tostring(key))
    end
    assert(type(descriptor.device) == "string" and descriptor.device ~= "", "JIT trace input device is invalid")
    assert(type(descriptor.dtype) == "string" and descriptor.dtype ~= "", "JIT trace input dtype is invalid")
    copy_array(descriptor.shape, "JIT trace input shape")
    copy_array(descriptor.strides, "JIT trace input strides")
    assert(#descriptor.shape == #descriptor.strides, "JIT trace input shape and strides must match rank")
    return descriptor
end

local function validate_input(descriptor, value, index)
    if descriptor.kind == "key" then
        assert(prng.is_key(value) and not prng.is_symbolic_key(value),
            "JIT trace input " .. index .. " expects an immutable random key")
        return
    end
    local state = tensor.state(value)
    assert(state and not state.buffer.symbolic, "JIT trace input " .. index .. " expects a concrete tensor")
    assert(state.buffer.device == descriptor.device and state.buffer.dtype == descriptor.dtype,
        "JIT trace input " .. index .. " device or dtype does not match the captured trace")
    assert(layout.same_shape(state.shape, descriptor.shape),
        "JIT trace input " .. index .. " shape does not match the captured trace")
    for axis = 1, #descriptor.shape do
        assert(state.strides[axis] == descriptor.strides[axis],
            "JIT trace input " .. index .. " strides do not match the captured trace")
    end
end

function serialize.import(payload)
    capture.require_eager("importing a JIT trace")
    replay_guard.reject("importing a JIT trace")
    assert(type(payload) == "string", "sm.jit_import expects a serialized trace string")
    local root = json.decode(payload)
    assert(type(root) == "table", "JIT trace payload must be a JSON object")
    local allowed = { format = true, inputs = true, outputs = true, nodes = true, constants = true }
    for key in pairs(root) do
        assert(allowed[key], "unexpected JIT trace field: " .. tostring(key))
    end
    assert(root.format == format_name, "unsupported JIT trace format")
    assert(type(root.inputs) == "table" and type(root.outputs) == "table" and type(root.nodes) == "table",
        "JIT trace payload is missing inputs, outputs, or nodes")
    local descriptors = {}
    for index, descriptor in ipairs(root.inputs) do
        descriptor = validate_descriptor(descriptor, index)
        if descriptor.alias == nil then
            assert(#root.inputs == 1, "JIT traces with multiple inputs and no alias metadata must be re-exported")
            descriptor.alias = index
        end
        local alias = exact_integer(descriptor.alias, "JIT trace input alias", 1)
        assert(alias <= index, "JIT trace input alias points forward")
        if alias ~= index then
            local origin = descriptors[alias]
            assert(origin.alias == alias and origin.kind == descriptor.kind and origin.dtype == descriptor.dtype
                and origin.device == descriptor.device
                and (descriptor.kind == "key" or (layout.same_shape(origin.shape, descriptor.shape)
                    and layout.same_shape(origin.strides, descriptor.strides))),
                "JIT trace input alias does not match its original descriptor")
        end
        descriptors[index] = descriptor
    end
    assert(#descriptors == #root.inputs, "JIT trace inputs must be a dense array")
    local constants = {}
    if root.constants ~= nil then
        assert(type(root.constants) == "table", "JIT trace constants must be a dense array")
        for index, wire in ipairs(root.constants) do constants[index] = decode_tensor(wire, index) end
        assert(#constants == #root.constants, "JIT trace constants must be a dense array")
    end
    local output_slots = copy_array(root.outputs, "JIT trace outputs")
    assert(#output_slots > 0, "JIT trace must contain at least one output")
    for index, slot in ipairs(output_slots) do
        assert(type(slot) == "number" and slot == slot and slot ~= 0 and math.abs(slot) < 2^53
            and slot % 1 == 0, "JIT trace output slot " .. index .. " must be a nonzero exact integer")
        if slot < 0 then
            assert(-slot <= #constants, "JIT trace output constant slot " .. index .. " is out of range")
        end
    end
    local nodes = {}
    local node_allowed = { name = true, count = true, refs = true, args = true, shape = true,
        device = true, dtype = true, pointwise = true }
    for index, wire in ipairs(root.nodes) do
        assert(type(wire) == "table", "JIT trace node is malformed")
        for key in pairs(wire) do
            assert(node_allowed[key], "unexpected JIT trace node field: " .. tostring(key))
        end
        assert(type(wire.name) == "string" and wire.name ~= "", "JIT trace node name is invalid")
        require_stateless(wire.name)
        local count = exact_integer(wire.count, "JIT trace node count", 1)
        assert(type(wire.refs) == "table" and type(wire.args) == "table"
            and #wire.refs == count and #wire.args == count,
            "JIT trace node arguments must match count at node " .. index)
        local refs, args = {}, {}
        local max_output_before = #descriptors + index - 1
        for slot = 1, count do
            local ref = wire.refs[slot]
            assert(type(ref) == "number" and ref > -2^53 and ref < 2^53 and ref % 1 == 0,
                "JIT trace node reference is invalid at node " .. index)
            if ref > 0 then
                assert(ref <= max_output_before, "JIT trace node reference points forward at node " .. index)
                refs[slot] = ref
            elseif ref < 0 then
                assert(-ref <= #constants, "JIT trace node constant reference is out of range at node " .. index)
                refs[slot] = ref
            end
            args[slot] = restore_arg(wire.args[slot])
        end
        local node = { name = wire.name, count = count, refs = refs, args = args }
        if wire.shape ~= nil or wire.device ~= nil or wire.dtype ~= nil or wire.pointwise ~= nil then
            assert(type(wire.shape) == "table" and type(wire.device) == "string"
                and type(wire.dtype) == "string",
                "JIT trace node metadata is incomplete at node " .. index)
            node.shape = copy_array(wire.shape, "JIT trace node shape")
            node.device, node.dtype = wire.device, wire.dtype
            if wire.pointwise ~= nil then
                assert(wire.pointwise == true, "JIT trace node pointwise metadata is invalid")
                local pointwise = ops.pointwise(wire.name)
                assert(type(pointwise) == "function" or pointwise == true,
                    "JIT trace node pointwise operation is unavailable: " .. wire.name)
                node.pointwise = pointwise
            end
        end
        nodes[index] = node
    end
    assert(#nodes == #root.nodes, "JIT trace nodes must be a dense array")
    local max_slot = #descriptors + #nodes
    for _, slot in ipairs(output_slots) do
        if slot > 0 then assert(slot <= max_slot, "JIT trace output slot is out of range") end
    end
    local graph = { inputs = #descriptors, outputs = output_slots, nodes = nodes, constants = constants }
    graph.regions = fusion(graph)
    return function(...)
        capture.require_eager("calling an imported JIT trace")
        replay_guard.reject("calling an imported JIT trace")
        assert(precision.get("autocast") == "float32", "BF16 autocast is currently eager-only")
        local count = select("#", ...)
        assert(count <= #descriptors, "imported JIT trace expects at most " .. #descriptors .. " inputs")
        local values, aliases = {}, {}
        for index = 1, count do
            local value = select(index, ...)
            validate_input(descriptors[index], value, index)
            local alias = aliases[value] or index
            assert(alias == descriptors[index].alias,
                "JIT trace input " .. index .. " aliasing does not match the captured trace")
            aliases[value] = alias
            values[index] = value
        end
        assert(count == #descriptors, "imported JIT trace expects " .. #descriptors .. " inputs")
        return execute(graph, values)
    end
end

return serialize
