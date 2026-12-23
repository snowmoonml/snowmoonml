-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local joining = require("snowmoon.ops.primitives.concat")
local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")

local ELLIPSIS_BASE = 1000

local function label_name(label)
    if label >= ELLIPSIS_BASE then return "..." end
    return string.char(label)
end

local function strip_spaces(equation)
    return (equation:gsub("%s+", ""))
end

local function split_commas(text)
    if text == "" then return { "" } end
    local result, start = {}, 1
    while true do
        local position = text:find(",", start, true)
        if not position then
            result[#result + 1] = text:sub(start)
            break
        end
        result[#result + 1] = text:sub(start, position - 1)
        start = position + 1
    end
    return result
end

local function parse_tokens(text, allow_ellipsis, context)
    local tokens, index, ellipsis_seen = {}, 1, false
    while index <= #text do
        local character = text:sub(index, index)
        if character == "." then
            assert(text:sub(index, index + 2) == "...", "einsum " .. context .. " has invalid ellipsis")
            assert(allow_ellipsis, "einsum " .. context .. " does not allow ellipsis")
            assert(not ellipsis_seen, "einsum " .. context .. " contains more than one ellipsis")
            ellipsis_seen = true
            tokens[#tokens + 1] = { ellipsis = true }
            index = index + 3
        else
            assert(character:match("[A-Za-z]"), "einsum " .. context .. " has invalid subscript '" .. character .. "'")
            tokens[#tokens + 1] = string.byte(character)
            index = index + 1
        end
    end
    return tokens
end

local function parse_equation(equation)
    assert(type(equation) == "string", "einsum expects an equation string")
    local compact = strip_spaces(equation)
    local arrow = compact:find("->", 1, true)
    local input_text, output_text, explicit
    if arrow then
        assert(not compact:find("->", arrow + 2, true), "einsum equation contains more than one '->'")
        input_text, output_text, explicit = compact:sub(1, arrow - 1), compact:sub(arrow + 2), true
    else
        input_text, explicit = compact, false
    end
    assert(input_text ~= "", "einsum equations must contain at least one operand")
    local operand_parts = split_commas(input_text)
    local operands = {}
    for index, part in ipairs(operand_parts) do
        operands[index] = parse_tokens(part, true, "operand " .. index)
    end
    local output
    if explicit then output = parse_tokens(output_text, true, "output") end
    return operands, output
end

local function make_set(labels)
    local set = {}
    for _, label in ipairs(labels) do set[label] = true end
    return set
end

local function sorted_labels(labels)
    local copy = {}
    for index, label in ipairs(labels) do copy[index] = label end
    table.sort(copy)
    return copy
end

local function as_contiguous(value)
    local state = tensor.state(value)
    if layout.is_contiguous(state) then return value end
    return value:contiguous()
end

local function labels_map(labels)
    local map = {}
    for index, label in ipairs(labels) do map[label] = index end
    return map
end

local function reorder(value, current, target)
    if #current ~= #target then error("einsum internal label count mismatch") end
    if #current == 0 then return value end
    local axes = {}
    local map = labels_map(current)
    for index, label in ipairs(target) do
        local axis = map[label]
        assert(axis, "einsum internal missing label " .. label_name(label))
        axes[index] = axis
    end
    local same = true
    for index, axis in ipairs(axes) do
        if axis ~= index then same = false break end
    end
    if same then return value end
    return value:permute(axes)
end

local function align_to(value, current, target)
    local map = labels_map(current)
    local shape = value:shape()
    local axes, target_shape, missing = {}, {}, false
    for index, label in ipairs(target) do
        local axis = map[label]
        if axis then
            axes[#axes + 1] = axis
            target_shape[#target_shape + 1] = shape[axis]
        else
            target_shape[#target_shape + 1] = 1
            missing = true
        end
    end
    assert(#axes == #current, "einsum internal label alignment")
    local result = value
    if #axes > 0 then result = result:permute(axes) end
    if missing then
        result = as_contiguous(result):reshape(target_shape)
    end
    return result
end

local function expand_axis(value, axis, target, label)
    local shape = value:shape()
    local current = shape[axis]
    assert(current == 1 or current == target, "einsum subscript '" .. label_name(label) .. "' has incompatible dimensions")
    if current == target then return value end
    shape[axis] = target
    return value:expand(shape)
end

local function extract_diagonals(value, labels)
    while true do
        local seen, duplicate = {}, nil
        for _, label in ipairs(labels) do
            if seen[label] then duplicate = label break end
            seen[label] = true
        end
        if duplicate == nil then break end
        local first, second
        for index, label in ipairs(labels) do
            if label == duplicate then
                if first == nil then first = index else second = index break end
            end
        end
        local shape = value:shape()
        assert(shape[first] == shape[second],
            "einsum repeated subscript '" .. label_name(duplicate) .. "' requires matching dimensions")
        local extent, rank = shape[first], #labels
        local others, order, other_labels = {}, {}, {}
        for index = 1, rank do
            if index ~= first and index ~= second then
                others[#others + 1] = index
                order[#order + 1] = index
                other_labels[#other_labels + 1] = labels[index]
            end
        end
        order[#order + 1] = first
        order[#order + 1] = second
        local permuted = value:permute(order)
        if extent == 0 then
            local new_shape = {}
            local permuted_shape = permuted:shape()
            for index = 1, #others do new_shape[index] = permuted_shape[index] end
            new_shape[#new_shape + 1] = 0
            value = as_contiguous(permuted):reshape(new_shape)
        else
            local pieces = {}
            for index = 1, extent do
                local piece = permuted:select(rank, index):select(rank - 1, index)
                pieces[index] = piece
            end
            value = joining.stack(pieces, #others + 1)
        end
        labels = other_labels
        labels[#labels + 1] = duplicate
    end
    return value, labels
end

local function private_reduce(operands, output_set)
    local changed = true
    while changed do
        changed = false
        local counts = {}
        for _, operand in ipairs(operands) do
            for _, label in ipairs(operand.labels) do
                counts[label] = (counts[label] or 0) + 1
            end
        end
        for _, operand in ipairs(operands) do
            local index = 1
            while index <= #operand.labels do
                local label = operand.labels[index]
                if not output_set[label] and (counts[label] or 0) == 1 then
                    operand.value = operand.value:sum(index)
                    table.remove(operand.labels, index)
                    counts[label] = 0
                    changed = true
                else
                    index = index + 1
                end
            end
        end
    end
end

local function operand_shape_by_label(operand)
    local shape = operand.value:shape()
    local result = {}
    for index, label in ipairs(operand.labels) do result[label] = shape[index] end
    return result
end

local function pair_keep_set(left, right, output_set, presence)
    local left_set, right_set = make_set(left.labels), make_set(right.labels)
    local keep = {}
    for label in pairs(left_set) do
        local elsewhere = presence[label] - 1 - (right_set[label] and 1 or 0)
        if output_set[label] or elsewhere > 0 then keep[label] = true end
    end
    for label in pairs(right_set) do
        if not left_set[label] then
            local elsewhere = presence[label] - 1
            if output_set[label] or elsewhere > 0 then keep[label] = true end
        end
    end
    return keep
end

local function pair_cost(left, right)
    local left_shape, right_shape = operand_shape_by_label(left), operand_shape_by_label(right)
    local sizes = {}
    for label, extent in pairs(left_shape) do sizes[label] = extent end
    for label, extent in pairs(right_shape) do
        sizes[label] = math.max(sizes[label] or 1, extent)
    end
    local cost = 1
    for _, extent in pairs(sizes) do cost = cost * math.max(extent, 1) end
    local shared = 0
    for label in pairs(left_shape) do
        if right_shape[label] then shared = shared + 1 end
    end
    return shared, cost
end

local function contract_pair(left, right, keep_set)
    local left_set, right_set = make_set(left.labels), make_set(right.labels)
    local batch, contracted, left_only, right_only = {}, {}, {}, {}
    for _, label in ipairs(left.labels) do
        if right_set[label] then
            if keep_set[label] then batch[#batch + 1] = label
            else contracted[#contracted + 1] = label end
        else
            assert(keep_set[label], "einsum internal reduction of a private label")
            left_only[#left_only + 1] = label
        end
    end
    for _, label in ipairs(right.labels) do
        if not left_set[label] then
            assert(keep_set[label], "einsum internal reduction of a private label")
            right_only[#right_only + 1] = label
        end
    end
    batch, contracted, left_only, right_only =
        sorted_labels(batch), sorted_labels(contracted), sorted_labels(left_only), sorted_labels(right_only)

    if #contracted == 0 then
        local union_set = {}
        for label in pairs(left_set) do union_set[label] = true end
        for label in pairs(right_set) do union_set[label] = true end
        local result_labels = {}
        for label in pairs(union_set) do result_labels[#result_labels + 1] = label end
        result_labels = sorted_labels(result_labels)
        local a = align_to(left.value, left.labels, result_labels)
        local b = align_to(right.value, right.labels, result_labels)
        return { value = a * b, labels = result_labels }
    end

    local left_shape_map, right_shape_map = operand_shape_by_label(left), operand_shape_by_label(right)
    local left_axes, right_axes = labels_map(left.labels), labels_map(right.labels)
    local left_value, right_value = left.value, right.value
    for _, label in ipairs(contracted) do
        local a, b = left_shape_map[label], right_shape_map[label]
        assert(a == b or a == 1 or b == 1,
            "einsum subscript '" .. label_name(label) .. "' has incompatible dimensions")
        local target = math.max(a, b)
        if a ~= target then
            left_value = expand_axis(left_value, left_axes[label], target, label)
            left_shape_map[label] = target
        end
        if b ~= target then
            right_value = expand_axis(right_value, right_axes[label], target, label)
            right_shape_map[label] = target
        end
    end
    for _, label in ipairs(batch) do
        local a, b = left_shape_map[label], right_shape_map[label]
        assert(a == b or a == 1 or b == 1,
            "einsum subscript '" .. label_name(label) .. "' has incompatible dimensions")
    end

    local left_order = {}
    for _, label in ipairs(batch) do left_order[#left_order + 1] = label end
    for _, label in ipairs(left_only) do left_order[#left_order + 1] = label end
    for _, label in ipairs(contracted) do left_order[#left_order + 1] = label end
    local right_order = {}
    for _, label in ipairs(batch) do right_order[#right_order + 1] = label end
    for _, label in ipairs(contracted) do right_order[#right_order + 1] = label end
    for _, label in ipairs(right_only) do right_order[#right_order + 1] = label end

    local left_permuted = as_contiguous(reorder(left_value, left.labels, left_order))
    local right_permuted = as_contiguous(reorder(right_value, right.labels, right_order))
    local left_shape, right_shape = left_permuted:shape(), right_permuted:shape()
    local nb, nl, nc, nr = #batch, #left_only, #contracted, #right_only
    local function product(shape, first, last)
        local result = 1
        for index = first, last do result = result * shape[index] end
        return result
    end
    local left_size = product(left_shape, nb + 1, nb + nl)
    local contract_size = product(left_shape, nb + nl + 1, nb + nl + nc)
    local right_contract = product(right_shape, nb + 1, nb + nc)
    assert(contract_size == right_contract, "einsum internal contraction size mismatch")
    local right_size = product(right_shape, nb + nc + 1, nb + nc + nr)
    local left_flat = {}
    for index = 1, nb do left_flat[index] = left_shape[index] end
    left_flat[#left_flat + 1] = left_size
    left_flat[#left_flat + 1] = contract_size
    local right_flat = {}
    for index = 1, nb do right_flat[index] = right_shape[index] end
    right_flat[#right_flat + 1] = contract_size
    right_flat[#right_flat + 1] = right_size
    local product_tensor = left_permuted:reshape(left_flat):matmul(right_permuted:reshape(right_flat))
    local product_shape = product_tensor:shape()
    local result_shape = {}
    for index = 1, nb do result_shape[#result_shape + 1] = product_shape[index] end
    for index = 1, nl do result_shape[#result_shape + 1] = left_shape[nb + index] end
    for index = 1, nr do result_shape[#result_shape + 1] = right_shape[nb + nc + index] end
    local result_labels = {}
    for _, label in ipairs(batch) do result_labels[#result_labels + 1] = label end
    for _, label in ipairs(left_only) do result_labels[#result_labels + 1] = label end
    for _, label in ipairs(right_only) do result_labels[#result_labels + 1] = label end
    return { value = product_tensor:reshape(result_shape), labels = result_labels }
end

local function setup_operands(specs, ...)
    local count = select("#", ...)
    assert(count == #specs, ("einsum equation expects %d operands but received %d"):format(#specs, count))
    local operands, max_ellipsis, any_ellipsis = {}, 0, false
    local letter_counts, origin_device, origin_dtype = {}, nil, nil
    for index, tokens in ipairs(specs) do
        local value = select(index, ...)
        local state = assert(tensor.state(value), "einsum expects tensor arguments")
        local format, device = state.buffer.dtype, state.buffer.device
        assert(format == "float32" or format == "float64", "einsum supports float32 and float64 tensors")
        if origin_device == nil then origin_device, origin_dtype = device, format else
            assert(device == origin_device and format == origin_dtype,
                "einsum operands must share a device and dtype")
        end
        local letters, has_ellipsis, ellipsis_count = 0, false, 0
        for _, token in ipairs(tokens) do
            if type(token) == "table" then
                has_ellipsis = true
                any_ellipsis = true
            else
                letters = letters + 1
                letter_counts[token] = (letter_counts[token] or 0) + 1
            end
        end
        local rank = #state.shape
        if has_ellipsis then
            assert(rank >= letters, "einsum operand " .. index .. " has more subscripts than dimensions")
            ellipsis_count = rank - letters
            max_ellipsis = math.max(max_ellipsis, ellipsis_count)
        else
            assert(rank == letters, ("einsum operand %d has %d subscripts for a %d-dimensional tensor")
                :format(index, letters, rank))
        end
        operands[index] = { value = value, tokens = tokens, has_ellipsis = has_ellipsis,
            ellipsis_count = ellipsis_count }
    end
    return operands, max_ellipsis, any_ellipsis, letter_counts
end

local function materialize(operand, max_ellipsis)
    local value, labels = operand.value, {}
    if operand.has_ellipsis then
        local prefix = 0
        for _, token in ipairs(operand.tokens) do
            if type(token) == "table" then break end
            prefix = prefix + 1
        end
        local missing = max_ellipsis - operand.ellipsis_count
        if missing > 0 then
            local shape = tensor.state(value).shape
            local new_shape = {}
            for index = 1, prefix do new_shape[#new_shape + 1] = shape[index] end
            for _ = 1, missing do new_shape[#new_shape + 1] = 1 end
            for index = prefix + 1, #shape do new_shape[#new_shape + 1] = shape[index] end
            value = as_contiguous(value):reshape(new_shape)
        end
        for _, token in ipairs(operand.tokens) do
            if type(token) == "table" then
                for index = 1, max_ellipsis do labels[#labels + 1] = ELLIPSIS_BASE + index end
            else
                labels[#labels + 1] = token
            end
        end
    else
        for _, token in ipairs(operand.tokens) do labels[#labels + 1] = token end
    end
    assert(#labels == #tensor.state(value).shape, "einsum internal subscript rank mismatch")
    value, labels = extract_diagonals(value, labels)
    return { value = value, labels = labels }
end

local function build_output(explicit_output, any_ellipsis, max_ellipsis, letter_counts)
    local result = {}
    if explicit_output then
        local seen_ellipsis = false
        for _, token in ipairs(explicit_output) do
            if type(token) == "table" then
                assert(any_ellipsis, "einsum output ellipsis is not present in any input operand")
                assert(not seen_ellipsis, "einsum output contains more than one ellipsis")
                seen_ellipsis = true
                for index = 1, max_ellipsis do result[#result + 1] = ELLIPSIS_BASE + index end
            else
                assert(letter_counts[token], "einsum output subscript '" .. label_name(token) .. "' is not in any input")
                result[#result + 1] = token
            end
        end
    else
        if any_ellipsis then
            for index = 1, max_ellipsis do result[#result + 1] = ELLIPSIS_BASE + index end
        end
        local singles = {}
        for label, count in pairs(letter_counts) do
            if count == 1 then singles[#singles + 1] = label end
        end
        table.sort(singles)
        for _, label in ipairs(singles) do result[#result + 1] = label end
    end
    local seen = {}
    for _, label in ipairs(result) do
        assert(not seen[label], "einsum output subscript '" .. label_name(label) .. "' appears more than once")
        seen[label] = true
    end
    return result, seen
end

local function einsum(equation, ...)
    local specs, explicit_output = parse_equation(equation)
    local raw_operands, max_ellipsis, any_ellipsis, letter_counts = setup_operands(specs, ...)
    local output_labels, output_set = build_output(explicit_output, any_ellipsis, max_ellipsis, letter_counts)
    local operands = {}
    for index, operand in ipairs(raw_operands) do
        operands[index] = materialize(operand, max_ellipsis)
    end
    private_reduce(operands, output_set)
    while #operands > 1 do
        local presence = {}
        for _, operand in ipairs(operands) do
            for _, label in ipairs(operand.labels) do
                presence[label] = (presence[label] or 0) + 1
            end
        end
        local best_i, best_j, best_shared, best_cost
        for first = 1, #operands - 1 do
            for second = first + 1, #operands do
                local shared, cost = pair_cost(operands[first], operands[second])
                if best_i == nil or shared > best_shared
                    or (shared == best_shared and cost < best_cost) then
                    best_i, best_j, best_shared, best_cost = first, second, shared, cost
                end
            end
        end
        local left, right = operands[best_i], operands[best_j]
        local keep = pair_keep_set(left, right, output_set, presence)
        local combined = contract_pair(left, right, keep)
        table.remove(operands, best_j)
        table.remove(operands, best_i)
        operands[#operands + 1] = combined
    end
    local result = operands[1]
    assert(#result.labels == #output_labels, "einsum internal output rank mismatch")
    result.value = reorder(result.value, result.labels, output_labels)
    return result.value
end

return einsum
