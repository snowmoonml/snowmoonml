-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local concatenate = require("snowmoon.ops.primitives.concat")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")
local transforms = require("snowmoon.ops.composites.transforms")

local op = registry.call
local rules = {}

-- A mapped operand has its batch axis first. An unmapped operand keeps its original shape.
local function prepend(first, tail)
    local shape = { first }
    for i, extent in ipairs(tail) do shape[i + 1] = extent end
    return shape
end

local function reshape(value, shape)
    if not layout.is_contiguous(tensor.state(value)) then value = op("clone", value, false) end
    return op("reshape", value, shape)
end

local function lift(value, size)
    return op("expand", op("stack_axis", value, 1), prepend(size, value:shape()))
end

local function pad_rank(value, rank, axis)
    for _ = #value:shape() + 1, rank do value = op("stack_axis", value, axis) end
    return value
end

local function pointwise(node, args, mapped)
    local rank = 0
    for i = 1, node.count do
        local state = tensor.state(args[i])
        if state then rank = math.max(rank, #state.shape - (mapped[i] and 1 or 0)) end
    end
    for i = 1, node.count do
        if mapped[i] then args[i] = pad_rank(args[i], rank + 1, 2) end
    end
    return op(node.name, unpack(args, 1, node.count))
end

for _, name in ipairs({ "isfinite", "isnan", "isinf", "cast", "to", "clone", "detach", "silu",
    "logaddexp", "weighted_log_probability", "silu_backward", "sigmoid_backward" }) do
    rules[name] = pointwise
end

local function reduce(node, args)
    local axis = args[2]
    if type(axis) == "number" then
        args[2] = axis + 1
    else
        local axes = {}
        if axis then
            for i, dimension in ipairs(axis) do axes[i] = dimension + 1 end
        else
            for dimension = 2, #args[1]:shape() do axes[#axes + 1] = dimension end
        end
        args[2] = axes
    end
    return op(node.name, unpack(args, 1, math.max(node.count, 2)))
end

for _, name in ipairs({ "sum", "mean", "max", "min", "var", "std", "any", "all" }) do
    rules[name] = reduce
end

local function shift_axis(node, args)
    args[2] = args[2] + 1
    return op(node.name, unpack(args, 1, node.count))
end

for _, name in ipairs({ "cumsum", "order_indices", "stack_axis", "slice", "select" }) do
    rules[name] = shift_axis
end

local function index_reduce(node, args, _, size)
    if args[2] ~= nil then return shift_axis(node, args) end
    local value = args[1]
    local shape = value:shape()
    local per_example = 1
    for axis = 2, #shape do per_example = per_example * shape[axis] end
    local result = op(node.name, reshape(value, { size, per_example }), 2, false, args[4])
    return reshape(result, prepend(size, node.shape))
end

rules.argmax, rules.argmin = index_reduce, index_reduce

function rules.softmax(_, args)
    local value, axis = args[1], args[2]
    local rank = #value:shape()
    if rank == 1 then return op("softmax", op("stack_axis", value, 2), 2):select(2, 1) end
    return op("softmax", value, axis and axis + 1 or rank)
end

function rules.transpose(_, args)
    return op("transpose", args[1], args[2] + 1, args[3] + 1)
end

function rules.permute(_, args)
    local axes = { 1 }
    for i, axis in ipairs(args[2]) do axes[i + 1] = axis + 1 end
    return op("permute", args[1], axes)
end

function rules.reshape(_, args, _, size)
    return reshape(args[1], prepend(size, args[2]))
end

function rules.expand(_, args, _, size)
    return op("expand", pad_rank(args[1], #args[2] + 1, 2), prepend(size, args[2]))
end

function rules.pad(_, args)
    local widths = { 0, 0 }
    for i, extent in ipairs(args[2]) do widths[i + 2] = extent end
    return op("pad", args[1], widths, args[3])
end

function rules.concat(node, args, mapped, size)
    local arity = node.count - 3
    for i = 1, arity do
        if not mapped[i] then args[i] = lift(args[i], size) end
    end
    args[arity + 1] = args[arity + 1] + 1
    return op("concat", unpack(args, 1, node.count))
end

function rules.matmul(_, args, mapped)
    local left, right = args[1], args[2]
    local left_rank = #left:shape() - (mapped[1] and 1 or 0)
    local right_rank = #right:shape() - (mapped[2] and 1 or 0)
    if left_rank == 1 and mapped[1] and not mapped[2] and right_rank <= 2 then
        -- With shared weights, a batch of left vectors is already a single matrix.
        return op("matmul", left, right)
    end

    if not mapped[1] then left = op("stack_axis", left, 1) end
    if not mapped[2] then right = op("stack_axis", right, 1) end
    if left_rank == 1 then left = op("stack_axis", left, 2) end
    if right_rank == 1 then right = op("stack_axis", right, 3) end
    local rank = math.max(2, left_rank, right_rank) + 1
    local result = op("matmul", pad_rank(left, rank, 2), pad_rank(right, rank, 2))
    if right_rank == 1 then result = result:select(rank, 1) end
    if left_rank == 1 then result = result:select(rank - 1, 1) end
    return result
end

local function indexed(node, args, mapped, size)
    local arity = node.count - 1
    for i = 1, arity do
        if not mapped[i] then args[i] = lift(args[i], size) end
    end
    args[node.count] = args[node.count] + 1
    return op(node.name, unpack(args, 1, node.count))
end

rules.gather, rules.scatter, rules.scatter_add = indexed, indexed, indexed

local function flatten_native_batch(node, args, _, size)
    local value = args[1]
    local physical = value:shape()
    assert(#physical >= 2, "sm.vmap spatial rule expects a batch axis")
    local flat = { physical[1] * physical[2] }
    for dimension = 3, #physical do flat[#flat + 1] = physical[dimension] end
    local call_args = { reshape(value, flat) }
    for slot = 2, node.count do call_args[slot] = args[slot] end
    local result = op(node.name, unpack(call_args, 1, node.count))
    return reshape(result, prepend(size, node.shape))
end

for _, name in ipairs({ "unfold1d", "unfold2d", "fold2d", "unfold3d", "fold3d",
    "pool2d", "pool3d", "adaptive_pool3d" }) do
    rules[name] = flatten_native_batch
end

function rules.unsqueeze(node, args, mapped, size)
    if not mapped[1] then return op(node.name, unpack(args, 1, node.count)), false end
    local logical_rank = #args[1]:shape() - 1
    local axis = args[2]
    if axis < 0 then axis = logical_rank + 2 + axis end
    return op("unsqueeze", args[1], axis + 1)
end

function rules.squeeze(node, args, mapped, size)
    if not mapped[1] then return op(node.name, unpack(args, 1, node.count)), false end
    local physical = args[1]:shape()
    local logical_rank = #physical - 1
    local axis = args[2]
    if axis == nil then
        local result = args[1]
        for dimension = #physical, 2, -1 do
            if physical[dimension] == 1 then result = op("squeeze", result, dimension) end
        end
        return result
    end
    if axis < 0 then axis = logical_rank + axis + 1 end
    return op("squeeze", args[1], axis + 1)
end

function rules.fold3d(node, args, _, size)
    local value = args[1]
    local physical = value:shape()
    assert(#physical >= 2, "sm.vmap spatial rule expects a batch axis")
    local flat = { physical[1] * physical[2] }
    for dimension = 3, #physical do flat[#flat + 1] = physical[dimension] end
    local shape = {}
    for dimension = 1, #args[2] do shape[dimension] = args[2][dimension] end
    shape[1] = flat[1]
    local call_args = { reshape(value, flat), shape }
    for slot = 3, node.count do call_args[slot] = args[slot] end
    local result = op(node.name, unpack(call_args, 1, node.count))
    return reshape(result, prepend(size, node.shape))
end

function rules.depthwise2d(node, args, mapped, size)
    assert(not mapped[2], "sm.vmap cannot batch depthwise2d weights")
    local value = args[1]
    local physical = value:shape()
    assert(#physical >= 2, "sm.vmap spatial rule expects a batch axis")
    local flat = { physical[1] * physical[2] }
    for dimension = 3, #physical do flat[#flat + 1] = physical[dimension] end
    local result = op("depthwise2d", reshape(value, flat), args[2])
    return reshape(result, prepend(size, node.shape))
end

function rules.resize_axis_lookup(node, args, mapped, size)
    if not mapped[1] then return op(node.name, unpack(args, 1, node.count)), false end
    assert(size > 0, "sm.vmap resize2d requires a positive mapped size")
    local first = args[1]:select(1, 1)
    return op(node.name, first, args[2], args[3], args[4], args[5], args[6]), false
end

function rules.select_class(_, args, mapped, size)
    local values = mapped[1] and args[1] or lift(args[1], size)
    local indices = mapped[2] and args[2] or lift(args[2], size)
    return op("gather", values, op("stack_axis", indices, 3), 3):select(3, 1)
end

function rules.embedding_lookup(node, args, mapped, size)
    if not mapped[1] then return op("embedding_lookup", unpack(args, 1, node.count)) end
    assert(not args[3], "sm.vmap cannot batch embedding weights with a padding index")
    local weights = args[1]
    local indices = mapped[2] and args[2] or lift(args[2], size)
    local values = 1
    local shape = indices:shape()
    for axis = 2, #shape do values = values * shape[axis] end
    local columns = weights:shape()[3]
    indices = reshape(indices, { size, values, 1 }):expand({ size, values, columns })
    return reshape(op("gather", weights, indices, 2), prepend(size, node.shape))
end

function rules.cross_entropy_targets(node, args, mapped, size)
    local labels = mapped[1] and args[1] or lift(args[1], size)
    local mask = args[2]
    if tensor.state(mask) then
        if not mapped[2] then mask = lift(mask, size) end
        mask = reshape(mask, { mask:numel() })
    end
    return reshape(op(node.name, reshape(labels, { labels:numel() }), mask, args[3], args[4]),
        prepend(size, node.shape))
end

local function embedding_bag_rule(node, args, mapped, size)
    local outputs = {}
    for example = 1, size do
        local call = {}
        for slot = 1, node.count do
            local value = args[slot]
            if mapped[slot] then value = op("select", value, 1, example) end
            call[slot] = value
        end
        local output = op(node.name, unpack(call, 1, node.count))
        outputs[example] = op("stack_axis", output, 1)
    end
    if #outputs == 1 then return outputs[1] end
    outputs[#outputs + 1], outputs[#outputs + 2], outputs[#outputs + 3] = 1, "float32", false
    return op("concat", unpack(outputs, 1, #outputs))
end

rules.embedding_bag, rules.weighted_embedding_bag = embedding_bag_rule, embedding_bag_rule

local function per_example(node, args, mapped, size, dtype, integer)
    local rows = {}
    for example = 1, size do
        local call = {}
        for slot = 1, node.count do
            local value = args[slot]
            if mapped[slot] then value = op("select", value, 1, example) end
            call[slot] = value
        end
        rows[example] = op("stack_axis", op(node.name, unpack(call, 1, node.count)), 1)
    end
    if #rows == 1 then return rows[1] end
    rows[#rows + 1], rows[#rows + 2], rows[#rows + 3] = 1, dtype, integer
    return op("concat", unpack(rows, 1, #rows))
end

function rules.attention_document_mask(node, args, mapped, size)
    return per_example(node, args, mapped, size, "float32", false)
end
rules.attention_position_mask = rules.attention_document_mask
rules.rope_tables = rules.attention_document_mask

function rules.attention_causal_mask(node, args)
    return op(node.name, unpack(args, 1, node.count)), false
end

function rules.nonzero_fixed(node, args, mapped, size)
    if not mapped[1] then return op(node.name, unpack(args, 1, node.count)), false end
    local rows = {}
    for example = 1, size do
        local sample = op("select", args[1], 1, example)
        local packed = op("nonzero_fixed", sample, args[2])
        rows[example] = op("stack_axis", packed, 1)
    end
    if #rows == 1 then return rows[1] end
    rows[#rows + 1], rows[#rows + 2], rows[#rows + 3] = 1, "int64", true
    return op("concat", unpack(rows, 1, #rows))
end

local function recurrent_zero(node, args, mapped, size, states)
    if not mapped[1] then return op(node.name, unpack(args, 1, node.count)), false end
    local sample = op("select", args[1], 1, 1)
    local zero
    if states then zero = op(node.name, sample, args[2], args[3])
    else zero = op(node.name, sample, args[2]) end
    return lift(zero, size)
end

function rules.recurrent_zero_state(node, args, mapped, size)
    return recurrent_zero(node, args, mapped, size, false)
end

function rules.recurrent_zero_states(node, args, mapped, size)
    return recurrent_zero(node, args, mapped, size, true)
end

function rules.masked_scatter(node, args, mapped, size)
    local outputs = {}
    for example = 1, size do
        local input = mapped[1] and args[1]:select(1, example) or args[1]
        local mask = mapped[2] and args[2]:select(1, example) or args[2]
        local source = mapped[3] and args[3]:select(1, example) or args[3]
        outputs[example] = transforms.masked_scatter(input, mask, source)
    end
    return concatenate.stack(outputs, 1)
end

local random = { dropout = true, philox_dropout = true }

return {
    lift = lift,
    apply = function(node, args, mapped, size)
        assert(not random[node.name], "random operations are unavailable inside sm.vmap: " .. node.name)
        if not next(mapped) then return op(node.name, unpack(args, 1, node.count)), false end
        local rule = rules[node.name] or (registry.pointwise(node.name) and pointwise)
        assert(rule, "sm.vmap has no batching rule for " .. node.name)
        local output, batched = rule(node, args, mapped, size)
        return output, batched ~= false
    end,
}
