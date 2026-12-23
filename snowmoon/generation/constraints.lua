-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Lexical constraints for constrained beam search, ported from the
-- HuggingFace Transformers v4.30 constraint state machine with one-based token IDs.
local constraints = {}

local function copy_tokens(tokens)
    local result = {}
    for index = 1, #tokens do result[index] = tokens[index] end
    return result
end

local function validate_phrase(tokens, label)
    assert(type(tokens) == "table", label .. " must be an array of positive token IDs")
    local length = #tokens
    assert(length > 0, label .. " must not be empty")
    for key in pairs(tokens) do
        assert(type(key) == "number" and key >= 1 and key <= length and key % 1 == 0,
            label .. " must be a dense array")
    end
    for index = 1, length do
        local token = tokens[index]
        assert(type(token) == "number" and token >= 1 and token < 2^53 and token % 1 == 0,
            label .. " entries must be positive exact integers")
    end
    return copy_tokens(tokens)
end

local methods_phrase = {}
local phrase_metatable = { __index = methods_phrase }

local function new_phrase(token_ids)
    local tokens = validate_phrase(token_ids, "phrase constraint")
    return setmetatable({
        token_ids = tokens, seqlen = #tokens, fulfilled_idx = 0, completed = false,
    }, phrase_metatable)
end

function methods_phrase:advance()
    if self.completed or self.fulfilled_idx >= self.seqlen then return nil end
    return self.token_ids[self.fulfilled_idx + 1]
end

function methods_phrase:does_advance(token_id)
    if self.completed or self.fulfilled_idx >= self.seqlen then return false end
    return token_id == self.token_ids[self.fulfilled_idx + 1]
end

function methods_phrase:update(token_id)
    local stepped, completed, reset = false, false, false
    if self:does_advance(token_id) then
        self.fulfilled_idx = self.fulfilled_idx + 1
        stepped = true
        if self.fulfilled_idx == self.seqlen then completed = true end
        self.completed = completed
    else
        reset = true
        self:reset()
    end
    return stepped, completed, reset
end

function methods_phrase:reset()
    self.completed = false
    self.fulfilled_idx = 0
end

function methods_phrase:remaining()
    return self.seqlen - self.fulfilled_idx
end

function methods_phrase:copy(stateful)
    local result = new_phrase(self.token_ids)
    if stateful then
        result.fulfilled_idx = self.fulfilled_idx
        result.completed = self.completed
    end
    return result
end

local function count_leaves(node)
    local count, children = 0, 0
    for _, child in pairs(node) do
        count = count + count_leaves(child)
        children = children + 1
    end
    if children == 0 then return 1 end
    return count
end

local function trie_next_tokens(root, current_seq)
    local node = root
    for index = 1, #current_seq do
        node = node[current_seq[index]]
        if node == nil then return {} end
    end
    local result = {}
    for token in pairs(node) do result[#result + 1] = token end
    table.sort(result)
    return result
end

local function trie_reached_leaf(root, current_seq)
    return #trie_next_tokens(root, current_seq) == 0
end

local methods_disjunctive = {}
local disjunctive_metatable = { __index = methods_disjunctive }

local function new_disjunctive(nested_token_ids)
    assert(type(nested_token_ids) == "table", "disjunctive constraint must be an array of token sequences")
    local outer_length = #nested_token_ids
    assert(outer_length > 0, "disjunctive constraint must be a non-empty array of token sequences")
    for key in pairs(nested_token_ids) do
        assert(type(key) == "number" and key >= 1 and key <= outer_length and key % 1 == 0,
            "disjunctive constraint must be a dense array")
    end
    local sentences, root, max_height = {}, {}, 0
    for index = 1, #nested_token_ids do
        local tokens = validate_phrase(nested_token_ids[index],
            "disjunctive constraint alternative " .. index)
        sentences[index] = tokens
        if #tokens > max_height then max_height = #tokens end
        local node = root
        for position = 1, #tokens do
            local token = tokens[position]
            if not node[token] then node[token] = {} end
            node = node[token]
        end
    end
    assert(count_leaves(root) == #sentences,
        "disjunctive constraint alternatives cannot contain duplicates or complete subsets of another alternative")
    return setmetatable({
        token_ids = sentences, trie = root, seqlen = max_height,
        current_seq = {}, completed = false,
    }, disjunctive_metatable)
end

function methods_disjunctive:advance()
    local tokens = trie_next_tokens(self.trie, self.current_seq)
    if #tokens == 0 then return nil end
    return tokens
end

function methods_disjunctive:does_advance(token_id)
    local next_tokens = trie_next_tokens(self.trie, self.current_seq)
    for index = 1, #next_tokens do
        if next_tokens[index] == token_id then return true end
    end
    return false
end

function methods_disjunctive:update(token_id)
    local stepped, reset = false, false
    if self:does_advance(token_id) then
        self.current_seq[#self.current_seq + 1] = token_id
        stepped = true
    else
        reset = true
        self:reset()
    end
    local completed = trie_reached_leaf(self.trie, self.current_seq)
    self.completed = completed
    return stepped, completed, reset
end

function methods_disjunctive:reset()
    self.completed = false
    self.current_seq = {}
end

function methods_disjunctive:remaining()
    if self.completed then return 0 end
    return self.seqlen - #self.current_seq
end

function methods_disjunctive:copy(stateful)
    local result = new_disjunctive(self.token_ids)
    if stateful then
        result.current_seq = copy_tokens(self.current_seq)
        result.completed = self.completed
    end
    return result
end

local methods_state = {}
local state_metatable = { __index = methods_state }

local function new_state(constraint_list)
    local max_seqlen = 0
    for index = 1, #constraint_list do
        if constraint_list[index].seqlen > max_seqlen then max_seqlen = constraint_list[index].seqlen end
    end
    local state = setmetatable({
        constraints = constraint_list, max_seqlen = max_seqlen,
        n_constraints = #constraint_list, completed = false,
    }, state_metatable)
    state:init_state()
    return state
end

function methods_state:init_state()
    self.complete_constraints = {}
    self.inprogress_constraint = nil
    self.pending_constraints = {}
    for index = 1, #self.constraints do
        self.pending_constraints[index] = self.constraints[index]:copy(false)
    end
end

function methods_state:get_bank()
    local addition = 0
    if self.inprogress_constraint then
        addition = self.max_seqlen - self.inprogress_constraint:remaining()
    end
    return #self.complete_constraints * self.max_seqlen + addition
end

function methods_state:advance()
    local token_list = {}
    if self.inprogress_constraint == nil then
        for _, constraint in ipairs(self.pending_constraints) do
            local advance = constraint:advance()
            if type(advance) == "number" then
                token_list[#token_list + 1] = advance
            elseif type(advance) == "table" then
                for _, token in ipairs(advance) do token_list[#token_list + 1] = token end
            end
        end
    else
        local advance = self.inprogress_constraint:advance()
        if type(advance) == "number" then
            token_list[1] = advance
        elseif type(advance) == "table" then
            for _, token in ipairs(advance) do token_list[#token_list + 1] = token end
        end
    end
    if #token_list == 0 then return nil end
    return token_list
end

function methods_state:reset(token_ids)
    self:init_state()
    if token_ids ~= nil then
        for index = 1, #token_ids do
            self:add(token_ids[index])
            if self.completed then break end
        end
    end
end

function methods_state:add(token_id)
    local complete, stepped = false, false
    if self.completed then return true, false end
    if self.inprogress_constraint ~= nil then
        local reset
        stepped, complete, reset = self.inprogress_constraint:update(token_id)
        if reset then
            self.pending_constraints[#self.pending_constraints + 1] =
                self.inprogress_constraint:copy(false)
            self.inprogress_constraint = nil
        end
        if complete then
            self.complete_constraints[#self.complete_constraints + 1] = self.inprogress_constraint
            self.inprogress_constraint = nil
            if #self.pending_constraints == 0 then self.completed = true end
        end
    else
        for index = 1, #self.pending_constraints do
            local constraint = self.pending_constraints[index]
            if constraint:does_advance(token_id) then
                local reset
                stepped, complete, reset = constraint:update(token_id)
                if complete then
                    self.complete_constraints[#self.complete_constraints + 1] = constraint
                    self.inprogress_constraint = nil
                elseif stepped then
                    self.inprogress_constraint = constraint
                end
                table.remove(self.pending_constraints, index)
                if #self.pending_constraints == 0 and self.inprogress_constraint == nil then
                    self.completed = true
                end
                break
            end
        end
    end
    return complete, stepped
end

function methods_state:copy(stateful)
    local result = new_state(self.constraints)
    if stateful then
        result.complete_constraints = {}
        for index = 1, #self.complete_constraints do
            result.complete_constraints[index] = self.complete_constraints[index]:copy(true)
        end
        if self.inprogress_constraint ~= nil then
            result.inprogress_constraint = self.inprogress_constraint:copy(true)
        end
        result.pending_constraints = {}
        for index = 1, #self.pending_constraints do
            result.pending_constraints[index] = self.pending_constraints[index]:copy(false)
        end
        result.completed = self.completed
    end
    return result
end

function constraints.parse_force_words(value)
    if value == nil or value == false then return {} end
    assert(type(value) == "table", "generation force_words_ids must be an array of token sequences or alternatives")
    local length = #value
    assert(length > 0, "generation force_words_ids must not be an empty array")
    for key in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= length and key % 1 == 0,
            "generation force_words_ids must be a dense array")
    end
    local result = {}
    for index = 1, length do
        local entry = value[index]
        assert(type(entry) == "table", "generation force_words_ids entries must be arrays")
        if type(entry[1]) == "table" then
            result[index] = new_disjunctive(entry)
        else
            result[index] = new_phrase(entry)
        end
    end
    return result
end

function constraints.collect_tokens(constraint_list)
    local result = {}
    for _, constraint in ipairs(constraint_list) do
        if constraint.token_ids[1] ~= nil and type(constraint.token_ids[1]) == "table" then
            for _, sentence in ipairs(constraint.token_ids) do
                for _, token in ipairs(sentence) do result[#result + 1] = token end
            end
        else
            for _, token in ipairs(constraint.token_ids) do result[#result + 1] = token end
        end
    end
    return result
end

function constraints.new_state(constraint_list)
    return new_state(constraint_list)
end

function constraints.check_complete(constraint_list, token_ids)
    local state = new_state(constraint_list)
    state:reset(token_ids)
    return state.completed
end

return constraints
