-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local bleu_methods = {}

local smooth_defaults = { floor = 0.1, ["add-k"] = 1 }
local smooth_allowed = { none = true, floor = true, ["add-k"] = true, exp = true }

local function new_bleu(options)
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "max_ngram_order" or name == "smooth_method" or name == "smooth_value"
            or name == "effective_order" or name == "lowercase" or name == "tokenizer",
            "unknown metric option: " .. tostring(name))
    end
    local order = options.max_ngram_order == nil and 4 or options.max_ngram_order
    assert(type(order) == "number" and order >= 1 and order < 2^53 and order % 1 == 0,
        "bleu max_ngram_order must be a positive exact integer")
    local method = options.smooth_method == nil and "exp" or options.smooth_method
    assert(type(method) == "string" and smooth_allowed[method],
        "bleu smooth_method must be none, floor, add-k, or exp")
    local value = options.smooth_value
    if value == nil then value = smooth_defaults[method] end
    if method == "floor" or method == "add-k" then
        assert(type(value) == "number" and value == value and value >= 0 and math.abs(value) < math.huge,
            "bleu smooth_value must be a finite non-negative number")
    else
        value = 0
    end
    local effective = options.effective_order
    if effective == nil then effective = false end
    assert(type(effective) == "boolean", "bleu effective_order must be a boolean")
    local lowercase = options.lowercase
    if lowercase == nil then lowercase = false end
    assert(type(lowercase) == "boolean", "bleu lowercase must be a boolean")
    local tokenizer = options.tokenizer == nil and "none" or options.tokenizer
    assert(tokenizer == "none" or tokenizer == "13a" or tokenizer == "char",
        "bleu tokenizer must be 'none', '13a', or 'char'")
    local counts, totals = {}, {}
    for index = 1, order do counts[index], totals[index] = 0, 0 end
    return setmetatable({
        _order = order, _smooth_method = method, _smooth_value = value,
        _effective_order = effective, _lowercase = lowercase, _tokenizer = tokenizer,
        _counts = counts, _totals = totals, _sys_len = 0, _ref_len = 0,
    }, { __index = bleu_methods })
end

local function check_dense_array(value, label)
    assert(type(value) == "table", label .. " must be a dense array")
    local length = #value
    for key in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= length and key % 1 == 0,
            label .. " must be a dense array")
    end
    return length
end

local function check_segment_references(value, index, prefix)
    prefix = prefix or "bleu"
    if type(value) == "string" then return { value } end
    assert(type(value) == "table", prefix .. " reference entry must be a string or a dense array of strings")
    local length = check_dense_array(value, prefix .. " reference entry " .. index)
    assert(length > 0, prefix .. " reference entry must contain at least one reference")
    local copy = {}
    for ref_index = 1, length do
        local reference = value[ref_index]
        assert(type(reference) == "string", prefix .. " reference entries must be strings")
        copy[ref_index] = reference
    end
    return copy
end

local function separator_13a(byte)
    return (byte >= 32 and byte <= 38)
        or (byte >= 40 and byte <= 43)
        or byte == 47
        or (byte >= 58 and byte <= 64)
        or (byte >= 91 and byte <= 96)
        or (byte >= 123 and byte <= 126)
end

local function tokenize_13a(segment)
    segment = segment:gsub("<skipped>", "")
    segment = segment:gsub("-\n", "")
    segment = segment:gsub("\n", " ")
    if segment:find("&", 1, true) then
        segment = segment:gsub("&quot;", '"')
        segment = segment:gsub("&amp;", "&")
        segment = segment:gsub("&lt;", "<")
        segment = segment:gsub("&gt;", ">")
    end
    local line = " " .. segment .. " "
    local separated = {}
    for index = 1, #line do
        local byte = line:byte(index)
        if separator_13a(byte) then
            separated[#separated + 1] = " "
            separated[#separated + 1] = string.char(byte)
            separated[#separated + 1] = " "
        else
            separated[#separated + 1] = string.char(byte)
        end
    end
    line = table.concat(separated)
    line = line:gsub("([^0-9])([.,])", "%1 %2 ")
    line = line:gsub("([.,])([^0-9])", " %1 %2")
    line = line:gsub("([0-9])(%-)", "%1 %2 ")
    return line
end

local function utf8_chars(text)
    local chars = {}
    local index = 1
    while index <= #text do
        local byte = text:byte(index)
        local width = 1
        if byte >= 192 and byte < 224 then width = 2
        elseif byte >= 224 and byte < 240 then width = 3
        elseif byte >= 240 and byte < 248 then width = 4 end
        chars[#chars + 1] = text:sub(index, index + width - 1)
        index = index + width
    end
    return chars
end

local function tokens_of(segment, lowercase, tokenizer)
    if lowercase then segment = segment:lower() end
    if tokenizer == "char" then
        local tokens = {}
        for _, char in ipairs(utf8_chars(segment)) do
            if not char:match("^%s$") then tokens[#tokens + 1] = char end
        end
        return tokens
    end
    segment = segment:gsub("%s+$", "")
    if tokenizer == "13a" then segment = tokenize_13a(segment) end
    local tokens = {}
    for token in segment:gmatch("%S+") do tokens[#tokens + 1] = token end
    return tokens
end

local function add_ngrams(map, tokens, order, start_index, step)
    for n = 1, order do
        for start = 1, #tokens - n + 1 do
            local parts = {}
            for offset = 0, n - 1 do
                local token = tokens[start + offset]
                parts[offset + 1] = #token .. ":" .. token
            end
            local key = table.concat(parts, "|")
            local entry = map[key]
            if entry == nil then
                map[key] = { count = 0, order = n }
                entry = map[key]
            end
            entry.count = entry.count + step
        end
    end
end

local function merge_reference_map(target, source)
    for key, entry in pairs(source) do
        local current = target[key]
        if current == nil then
            target[key] = { count = entry.count, order = entry.order }
        elseif entry.count > current.count then
            current.count = entry.count
        end
    end
end

local function closest_reference_length(hypothesis_length, reference_lengths)
    local closest_difference, closest_length = nil, nil
    for _, length in ipairs(reference_lengths) do
        local difference = math.abs(hypothesis_length - length)
        if closest_difference == nil or difference < closest_difference
            or (difference == closest_difference and length < closest_length) then
            closest_difference, closest_length = difference, length
        end
    end
    return closest_length
end

function bleu_methods:update(hypotheses, references)
    capture.require_eager("updating a metric")
    replay.reject("updating a metric")
    local hypothesis_count = check_dense_array(hypotheses, "bleu hypotheses")
    assert(hypothesis_count > 0, "bleu update expects at least one hypothesis")
    local reference_count = check_dense_array(references, "bleu references")
    assert(reference_count == hypothesis_count, "bleu references length must match hypotheses")
    local order = self._order
    local count_increments, total_increments = {}, {}
    for index = 1, order do count_increments[index], total_increments[index] = 0, 0 end
    local sys_increment, ref_increment = 0, 0
    for segment = 1, hypothesis_count do
        local hypothesis = hypotheses[segment]
        assert(type(hypothesis) == "string", "bleu hypotheses must be strings")
        local refs = check_segment_references(references[segment], segment, "bleu")
        local hyp_tokens = tokens_of(hypothesis, self._lowercase, self._tokenizer)
        local hyp_ngrams = {}
        add_ngrams(hyp_ngrams, hyp_tokens, order, 1, 1)
        local ref_ngrams, ref_lengths = {}, {}
        for ref_index = 1, #refs do
            local ref_tokens = tokens_of(refs[ref_index], self._lowercase, self._tokenizer)
            ref_lengths[ref_index] = #ref_tokens
            local current = {}
            for n = 1, order do
                for start = 1, #ref_tokens - n + 1 do
                    local parts = {}
                    for offset = 0, n - 1 do
                        local token = ref_tokens[start + offset]
                        parts[offset + 1] = #token .. ":" .. token
                    end
                    local key = table.concat(parts, "|")
                    local entry = current[key]
                    if entry == nil then
                        current[key] = { count = 1, order = n }
                    else
                        entry.count = entry.count + 1
                    end
                end
            end
            merge_reference_map(ref_ngrams, current)
        end
        for _, entry in pairs(hyp_ngrams) do
            local n = entry.order
            total_increments[n] = total_increments[n] + entry.count
            local reference = ref_ngrams[_]
            if reference ~= nil then
                count_increments[n] = count_increments[n] + math.min(entry.count, reference.count)
            end
        end
        sys_increment = sys_increment + #hyp_tokens
        ref_increment = ref_increment + closest_reference_length(#hyp_tokens, ref_lengths)
    end
    for index = 1, order do
        self._counts[index] = self._counts[index] + count_increments[index]
        self._totals[index] = self._totals[index] + total_increments[index]
        assert(self._counts[index] < 2^53 and self._totals[index] < 2^53,
            "BLUE count exceeds Lua's exact integer range")
    end
    self._sys_len = self._sys_len + sys_increment
    self._ref_len = self._ref_len + ref_increment
    return self
end

local function my_log(value)
    if value == 0 then return -9999999999 end
    return math.log(value)
end

function bleu_methods:compute()
    local order = self._order
    local correct, total = {}, {}
    for index = 1, order do correct[index], total[index] = self._counts[index], self._totals[index] end
    local sys_len, ref_len = self._sys_len, self._ref_len
    local bp = 1
    if sys_len < ref_len then
        bp = sys_len > 0 and math.exp(1 - ref_len / sys_len) or 0
    end
    local precisions = {}
    for index = 1, order do precisions[index] = 0 end
    local any_correct = false
    for index = 1, order do if correct[index] > 0 then any_correct = true end end
    if not any_correct then
        return { score = 0, precisions = precisions, bp = bp, sys_len = sys_len, ref_len = ref_len,
            counts = correct, totals = total }
    end
    local method, value = self._smooth_method, self._smooth_value
    local smooth_mteval, effective = 1, order
    for n = 1, order do
        if method == "add-k" and n > 1 then
            correct[n] = correct[n] + value
            total[n] = total[n] + value
        end
        if total[n] == 0 then break end
        if self._effective_order then effective = n end
        if correct[n] == 0 then
            if method == "exp" then
                smooth_mteval = smooth_mteval * 2
                precisions[n] = 100 / (smooth_mteval * total[n])
            elseif method == "floor" then
                precisions[n] = 100 * value / total[n]
            end
        else
            precisions[n] = 100 * correct[n] / total[n]
        end
    end
    local sum = 0
    for index = 1, effective do sum = sum + my_log(precisions[index]) end
    local score = bp * math.exp(sum / effective)
    return { score = score, precisions = precisions, bp = bp, sys_len = sys_len, ref_len = ref_len,
        counts = correct, totals = total }
end

function bleu_methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    for index = 1, self._order do self._counts[index], self._totals[index] = 0, 0 end
    self._sys_len, self._ref_len = 0, 0
    return self
end

return { bleu = new_bleu, check_dense_array = check_dense_array, check_segment_references = check_segment_references }
