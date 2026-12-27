-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- HuggingFace tokenizer.json loader for byte-level BPE and BERT WordPiece models.

local json = require("snowmoon.core.json")
local files = require("snowmoon.data.tokenizer.files")
local bpe = require("snowmoon.data.tokenizer.bpe")
local wordpiece = require("snowmoon.data.tokenizer.wordpiece")

local empty_config_fields = files.empty_config_fields
local join_path = files.join_path
local merge_config_fields = files.merge_config_fields
local parse_config_object = files.parse_config_object
local read_optional_json = files.read_optional_json
local validate_behavior = files.validate_behavior
local named_role_order = files.named_role_order
local add_special_spec = files.add_special_spec
local copy_spec = files.copy_spec

local function object(value, label)
    assert(type(value) == "table" and getmetatable(value) == json.object, label .. " must be a JSON object")
    return value
end

local function array(value, label)
    assert(type(value) == "table" and getmetatable(value) == json.array, label .. " must be a JSON array")
    return value
end

local function flag(value, default, label)
    if value == nil or value == json.null then return default end
    assert(type(value) == "boolean", label .. " must be a boolean")
    return value
end

local function normalize_bpe_normalizer(value, label)
    if value == nil or value == json.null then return false end
    object(value, label)
    if value.type == "Lowercase" then return true end
    if value.type == "NFC" then error("tokenizer.json NFC normalizer is not supported", 0) end
    if value.type == "Sequence" then
        local items = array(value.normalizers, label .. ".normalizers")
        local lowercase = false
        for index, item in ipairs(items) do
            local item_lower = normalize_bpe_normalizer(item, label .. ".normalizers[" .. index .. "]")
            if item_lower then
                assert(not lowercase, "tokenizer.json normalizer repeats Lowercase")
                lowercase = true
            end
        end
        return lowercase
    end
    error("tokenizer.json normalizer type is not supported: " .. tostring(value.type), 0)
end

local function parse_bert_normalizer(value, label)
    object(value, label)
    for key in pairs(value) do
        assert(key == "type" or key == "clean_text" or key == "handle_chinese_chars"
            or key == "lowercase" or key == "strip_accents",
            "unknown tokenizer.json BertNormalizer field: " .. tostring(key))
    end
    local clean = flag(value.clean_text, true, label .. ".clean_text")
    assert(clean == true, "tokenizer.json BertNormalizer clean_text=false is not supported")
    local chinese = flag(value.handle_chinese_chars, true, label .. ".handle_chinese_chars")
    local lowercase = flag(value.lowercase, true, label .. ".lowercase")
    local strip = value.strip_accents
    if strip == nil or strip == json.null then
        strip = lowercase
    else
        assert(type(strip) == "boolean", label .. ".strip_accents must be a boolean or null")
    end
    return { lowercase = lowercase, strip_accents = strip, tokenize_chinese = chinese }
end

local function normalize_wordpiece_normalizer(value, label)
    if value == nil or value == json.null then
        return { lowercase = false, strip_accents = false, tokenize_chinese = false }
    end
    object(value, label)
    if value.type == "BertNormalizer" then return parse_bert_normalizer(value, label) end
    if value.type == "Lowercase" then
        return { lowercase = true, strip_accents = false, tokenize_chinese = false }
    end
    if value.type == "NFC" then error("tokenizer.json NFC normalizer is not supported", 0) end
    if value.type == "Sequence" then
        local result = { lowercase = false, strip_accents = false, tokenize_chinese = false }
        for index, item in ipairs(array(value.normalizers, label .. ".normalizers")) do
            local parsed = normalize_wordpiece_normalizer(item, label .. ".normalizers[" .. index .. "]")
            result.lowercase = result.lowercase or parsed.lowercase
            result.strip_accents = result.strip_accents or parsed.strip_accents
            result.tokenize_chinese = result.tokenize_chinese or parsed.tokenize_chinese
        end
        return result
    end
    error("tokenizer.json normalizer type is not supported: " .. tostring(value.type), 0)
end

local function parse_bpe_template(value, label)
    if value == nil or value == json.null then return end
    object(value, label)
    if value.type ~= "TemplateProcessing" then
        error("tokenizer.json post_processor type is not supported: " .. tostring(value.type), 0)
    end
    if value.special_tokens ~= nil and value.special_tokens ~= json.null then
        local special = object(value.special_tokens, label .. ".special_tokens")
        assert(next(special) == nil, "tokenizer.json post_processor special token templates are not supported")
    end
    for _, key in ipairs({ "single", "pair" }) do
        if value[key] ~= nil and value[key] ~= json.null then
            for index, item in ipairs(array(value[key], label .. "." .. key)) do
                object(item, label .. "." .. key .. "[" .. index .. "]")
                if item.SpecialToken ~= nil then
                    error("tokenizer.json post_processor special token templates are not supported", 0)
                end
                local fields = 0
                for field in pairs(item) do
                    assert(field == "Sequence", label .. "." .. key .. " must reference sequences only")
                    fields = fields + 1
                end
                assert(fields == 1 and item.Sequence ~= nil, label .. "." .. key .. " must reference sequences only")
            end
        end
    end
end

local function parse_wordpiece_template(value, label, final_map, named_options)
    if value == nil or value == json.null then return end
    object(value, label)
    if value.type ~= "TemplateProcessing" then
        error("tokenizer.json post_processor type is not supported: " .. tostring(value.type), 0)
    end
    local special_map = {}
    if value.special_tokens ~= nil and value.special_tokens ~= json.null then
        for key, item in pairs(object(value.special_tokens, label .. ".special_tokens")) do
            local item_label = label .. ".special_tokens." .. tostring(key)
            object(item, item_label)
            for field in pairs(item) do
                assert(field == "id" or field == "ids" or field == "tokens",
                    "unknown tokenizer.json post_processor special token field: " .. tostring(field))
            end
            assert(type(item.id) == "string" and item.id ~= "", item_label .. ".id must be a nonempty string")
            local ids = array(item.ids, item_label .. ".ids")
            local tokens = array(item.tokens, item_label .. ".tokens")
            assert(#ids == 1 and type(ids[1]) == "number" and ids[1] >= 0 and ids[1] < 2^53
                and ids[1] % 1 == 0, item_label .. ".ids must contain one non-negative exact integer")
            assert(#tokens == 1 and type(tokens[1]) == "string" and tokens[1] ~= "",
                item_label .. ".tokens must contain one nonempty string")
            local resolved_id = final_map[tokens[1]]
            assert(resolved_id ~= nil, "tokenizer.json post_processor special token is not in vocabulary: "
                .. tokens[1])
            assert(resolved_id == ids[1] + 1, "tokenizer.json post_processor special token ID mismatch: "
                .. tokens[1])
            special_map[key] = tokens[1]
        end
    end
    local function template_items(list, item_label)
        local result = {}
        for index, item in ipairs(array(list, item_label)) do
            local position = item_label .. "[" .. index .. "]"
            object(item, position)
            local sequence, special = item.Sequence, item.SpecialToken
            assert((sequence == nil) ~= (special == nil), position .. " must reference exactly one Sequence or SpecialToken")
            local entry
            if sequence ~= nil then
                object(sequence, position .. ".Sequence")
                for field in pairs(sequence) do
                    assert(field == "id" or field == "type_id", "unknown tokenizer.json Sequence field: "
                        .. tostring(field))
                end
                assert(sequence.id == "A" or sequence.id == "B",
                    position .. ".Sequence.id must be 'A' or 'B'")
                entry = { kind = "sequence", id = sequence.id }
            else
                object(special, position .. ".SpecialToken")
                for field in pairs(special) do
                    assert(field == "id" or field == "type_id", "unknown tokenizer.json SpecialToken field: "
                        .. tostring(field))
                end
                assert(type(special.id) == "string" and special.id ~= "",
                    position .. ".SpecialToken.id must be a nonempty string")
                local content = special_map[special.id]
                assert(content ~= nil, "tokenizer.json post_processor template references unknown special token: "
                    .. tostring(special.id))
                entry = { kind = "special", content = content }
            end
            result[#result + 1] = entry
        end
        return result
    end
    local single = value.single ~= nil and value.single ~= json.null
        and template_items(value.single, label .. ".single") or nil
    local pair = value.pair ~= nil and value.pair ~= json.null
        and template_items(value.pair, label .. ".pair") or nil
    local cls = named_options.cls_token == nil and "[CLS]" or named_options.cls_token
    local sep = named_options.sep_token == nil and "[SEP]" or named_options.sep_token
    local function expect_template(items, expected, template_label)
        assert(items ~= nil and #items == #expected, "tokenizer.json WordPiece post_processor template is not supported")
        for index, token in ipairs(expected) do
            local item = items[index]
            if token == "A" or token == "B" then
                assert(item.kind == "sequence" and item.id == token,
                    "tokenizer.json WordPiece post_processor template is not supported")
            else
                assert(item.kind == "special" and item.content == token,
                    "tokenizer.json WordPiece post_processor template is not supported")
            end
        end
    end
    if single ~= nil then expect_template(single, { cls, "A", sep }, label .. ".single") end
    if pair ~= nil then expect_template(pair, { cls, "A", sep, "B", sep }, label .. ".pair") end
    assert(single ~= nil or pair ~= nil, "tokenizer.json post_processor must define a template")
end

local function parse_added(value, label)
    if value == nil or value == json.null then return {} end
    local entries = {}
    for index, item in ipairs(array(value, label)) do
        local position = label .. "[" .. index .. "]"
        object(item, position)
        local allowed = { id = true, content = true, single_word = true, lstrip = true,
            rstrip = true, normalized = true, special = true, __type = true }
        for key in pairs(item) do
            assert(allowed[key], "unknown tokenizer.json added token field: " .. tostring(key))
        end
        local id = item.id
        assert(type(id) == "number" and id >= 0 and id < 2^53 and id % 1 == 0,
            position .. ".id must be a non-negative exact integer")
        local content = item.content
        assert(type(content) == "string" and content ~= "", position .. ".content must be nonempty")
        local special = flag(item.special, false, position .. ".special")
        local normalized = flag(item.normalized, not special, position .. ".normalized")
        entries[#entries + 1] = {
            id = id, spec = {
                content = content, special = special, normalized = normalized,
                lstrip = flag(item.lstrip, false, position .. ".lstrip"),
                rstrip = flag(item.rstrip, false, position .. ".rstrip"),
                single_word = flag(item.single_word, false, position .. ".single_word"),
            },
        }
    end
    table.sort(entries, function(left, right)
        if left.id ~= right.id then return left.id < right.id end
        return left.spec.content < right.spec.content
    end)
    return entries
end

local function parse_vocab(model)
    local vocab_object = object(model.vocab, "tokenizer.json model.vocab")
    local entries, seen_ids = {}, {}
    for token, id in pairs(vocab_object) do
        assert(type(token) == "string" and token ~= "", "tokenizer.json vocab tokens must be nonempty strings")
        assert(type(id) == "number" and id >= 0 and id < 2^53 and id % 1 == 0,
            "tokenizer.json vocab IDs must be non-negative exact integers")
        assert(not seen_ids[id], "tokenizer.json vocab contains duplicate ID: " .. tostring(id))
        seen_ids[id] = token
        entries[#entries + 1] = { token = token, id = id }
    end
    assert(#entries > 0, "tokenizer.json vocab must contain at least one token")
    for id = 0, #entries - 1 do
        assert(seen_ids[id] ~= nil, "tokenizer.json vocab IDs must be dense starting at zero")
    end
    table.sort(entries, function(left, right) return left.id < right.id end)
    local base_tokens, final_map = {}, {}
    for index, item in ipairs(entries) do
        base_tokens[index] = item.token
        final_map[item.token] = index
    end
    return base_tokens, final_map
end

local function prepare(directory, root, model, kind, defaults)
    local base_tokens, final_map = parse_vocab(model)
    local model_unk = model.unk_token
    if model_unk ~= nil and model_unk ~= json.null then
        assert(type(model_unk) == "string" and final_map[model_unk] ~= nil,
            "tokenizer.json model.unk_token must name a token in model.vocab")
    end
    local base_count = #base_tokens
    local added = parse_added(root.added_tokens, "tokenizer.json added_tokens")
    local extras, seen_contents = {}, {}
    for _, entry in ipairs(added) do
        local spec = entry.spec
        assert(not seen_contents[spec.content], "tokenizer.json added_tokens contains duplicate token: " .. spec.content)
        seen_contents[spec.content] = true
        if entry.id < base_count then
            assert(base_tokens[entry.id + 1] == spec.content,
                "tokenizer.json added token " .. spec.content .. " does not match vocab ID " .. entry.id)
        else
            local expected = base_count + #extras
            assert(entry.id == expected,
                "tokenizer.json added token IDs must be dense after the base vocabulary")
            assert(final_map[spec.content] == nil,
                "tokenizer.json added token duplicates vocabulary token: " .. spec.content)
            extras[#extras + 1] = spec.content
        end
    end
    for _, token in ipairs(extras) do
        base_tokens[#base_tokens + 1] = token
        final_map[token] = #base_tokens
    end

    local config_object = read_optional_json(join_path(directory, "tokenizer_config.json"),
        "tokenizer_config.json")
    local config_fields = config_object
        and parse_config_object(config_object, "tokenizer_config.json", true)
        or empty_config_fields()
    validate_behavior(config_fields.behavior, kind)
    local special_object = read_optional_json(join_path(directory, "special_tokens_map.json"),
        "special_tokens_map.json")
    local map_fields = special_object
        and parse_config_object(special_object, "special_tokens_map.json", false)
        or empty_config_fields()
    local merged = merge_config_fields(config_fields, map_fields)

    for _, entry in ipairs(config_fields.added_decoder) do
        local index = entry.id + 1
        if index <= #base_tokens then
            assert(base_tokens[index] == entry.spec.content,
                "tokenizer.json added_tokens_decoder entry " .. tostring(entry.id)
                    .. " does not match tokenizer vocabulary")
        end
    end
    local legacy_added_object = read_optional_json(join_path(directory, "added_tokens.json"), "added_tokens.json")
    local legacy_added = legacy_added_object
        and files.parse_added_tokens_json(legacy_added_object, "added_tokens.json") or {}
    for content, id in pairs(legacy_added) do
        local index = id + 1
        if index <= #base_tokens then
            assert(base_tokens[index] == content,
                "tokenizer.json added_tokens.json entry " .. content .. " does not match tokenizer vocabulary")
        end
    end

    local special_specs, special_order, special_contents = {}, {}, {}
    for _, token in ipairs(defaults or {}) do special_contents[token] = true end
    local named_options = {}
    local primary = {}
    local primary_roles = kind == "bpe" and { "unk_token", "bos_token", "eos_token" }
        or { "unk_token", "sep_token", "pad_token", "cls_token", "mask_token", "bos_token", "eos_token" }
    for _, role in ipairs(primary_roles) do primary[role] = true end
    for _, role in ipairs(named_role_order[kind]) do
        local value = merged.named[role]
        if value == false then
            if primary[role] then named_options[role] = false end
        elseif value ~= nil then
            local spec = copy_spec(value)
            spec.special = true
            add_special_spec(special_order, special_specs, spec, "special token role " .. role)
            special_contents[spec.content] = true
            if primary[role] then named_options[role] = spec.content end
        end
    end
    for _, item in ipairs(merged.additional) do
        local spec = copy_spec(item)
        spec.special = true
        add_special_spec(special_order, special_specs, spec, "special token")
        special_contents[spec.content] = true
    end

    local metadata = {}
    for _, entry in ipairs(added) do
        local spec = copy_spec(entry.spec)
        if special_contents[spec.content] then spec.special = true end
        metadata[#metadata + 1] = spec
    end
    for _, item in ipairs(special_order) do
        local found = false
        for _, spec in ipairs(metadata) do
            if spec.content == item.content then
                spec.special = true
                found = true
                break
            end
        end
        if not found then
            local spec = copy_spec(item)
            spec.special = true
            metadata[#metadata + 1] = spec
            if final_map[spec.content] == nil then
                base_tokens[#base_tokens + 1] = spec.content
                final_map[spec.content] = #base_tokens
            end
        end
    end
    local special_tokens = {}
    for index, item in ipairs(special_order) do special_tokens[index] = item.content end
    if named_options.unk_token == nil then
        if model_unk ~= nil and model_unk ~= json.null then
            named_options.unk_token = model_unk
        elseif kind == "bpe" and model_unk == json.null then
            named_options.unk_token = false
        end
    end
    return {
        base_tokens = base_tokens, final_map = final_map, added = added, metadata = metadata,
        special_tokens = special_tokens, named_options = named_options,
        behavior = config_fields.behavior,
    }
end

local function load_bpe(directory, root, model, common)
    if model.dropout ~= nil and model.dropout ~= json.null then
        local dropout = model.dropout
        if type(dropout) == "table" then
            dropout = object(dropout, "tokenizer.json model.dropout").p
        end
        assert(dropout == nil or dropout == json.null or dropout == 0,
            "tokenizer.json BPE dropout is not supported")
    end
    assert(model.continuing_subword_prefix == nil or model.continuing_subword_prefix == json.null
        or model.continuing_subword_prefix == false,
        "tokenizer.json BPE continuing_subword_prefix is not supported")
    assert(model.end_of_word_suffix == nil or model.end_of_word_suffix == json.null
        or model.end_of_word_suffix == false,
        "tokenizer.json BPE end_of_word_suffix is not supported")
    assert(not flag(model.fuse_unk, false, "tokenizer.json BPE fuse_unk"),
        "tokenizer.json BPE fuse_unk is not supported")
    assert(not flag(model.byte_fallback, false, "tokenizer.json BPE byte_fallback"),
        "tokenizer.json BPE byte_fallback is not supported")
    assert(not flag(model.ignore_merges, false, "tokenizer.json BPE ignore_merges"),
        "tokenizer.json BPE ignore_merges is not supported")

    local merges
    if model.merges == nil or model.merges == json.null then
        merges = {}
    else
        merges = array(model.merges, "tokenizer.json model.merges")
    end
    local normalized_merges = {}
    for index, merge in ipairs(merges) do
        if type(merge) == "string" then
            normalized_merges[index] = merge
        else
            local pair = array(merge, "tokenizer.json model.merges[" .. index .. "]")
            assert(#pair == 2 and type(pair[1]) == "string" and type(pair[2]) == "string",
                "tokenizer.json merges must be strings or two-token arrays")
            normalized_merges[index] = { pair[1], pair[2] }
        end
    end

    local lowercase = normalize_bpe_normalizer(root.normalizer, "tokenizer.json normalizer")
    local byte_level, add_prefix_space = false, false
    if root.pre_tokenizer ~= nil and root.pre_tokenizer ~= json.null then
        local pretok = object(root.pre_tokenizer, "tokenizer.json pre_tokenizer")
        assert(pretok.type == "ByteLevel",
            "tokenizer.json pre_tokenizer type is not supported: " .. tostring(pretok.type))
        byte_level = true
        add_prefix_space = flag(pretok.add_prefix_space, false, "tokenizer.json pre_tokenizer.add_prefix_space")
        assert(flag(pretok.use_regex, true, "tokenizer.json pre_tokenizer.use_regex") == true,
            "tokenizer.json ByteLevel use_regex=false is not supported")
    end
    if root.decoder ~= nil and root.decoder ~= json.null then
        local decoder = object(root.decoder, "tokenizer.json decoder")
        assert(decoder.type == "ByteLevel",
            "tokenizer.json decoder type is not supported: " .. tostring(decoder.type))
    end
    parse_bpe_template(root.post_processor, "tokenizer.json post_processor")

    local behavior = common.behavior
    if behavior.lowercase ~= nil then lowercase = behavior.lowercase end
    if behavior.byte_level ~= nil then byte_level = behavior.byte_level end
    if behavior.add_prefix_space ~= nil then add_prefix_space = behavior.add_prefix_space end
    local resolved = { vocab = common.base_tokens, merges = normalized_merges,
        special_tokens = common.special_tokens, added_tokens = common.metadata,
        byte_level = byte_level, lowercase = lowercase, add_prefix_space = add_prefix_space }
    for role, value in pairs(common.named_options) do resolved[role] = value end
    if behavior.add_bos_token ~= nil then resolved.add_bos_token = behavior.add_bos_token end
    if behavior.add_eos_token ~= nil then resolved.add_eos_token = behavior.add_eos_token end
    return bpe.new_bpe(resolved)
end

local function load_wordpiece(directory, root, model, common)
    local prefix = model.continuing_subword_prefix
    if prefix ~= nil and prefix ~= json.null then
        assert(prefix == "##", "tokenizer.json WordPiece continuing_subword_prefix is not supported: "
            .. tostring(prefix))
    end
    local model_chars = model.max_input_chars_per_word
    if model_chars ~= nil and model_chars ~= json.null then
        assert(type(model_chars) == "number" and model_chars >= 1 and model_chars < 2^53
            and model_chars % 1 == 0,
            "tokenizer.json WordPiece max_input_chars_per_word must be a positive exact integer")
    end
    local normalizer = normalize_wordpiece_normalizer(root.normalizer, "tokenizer.json normalizer")
    if root.pre_tokenizer ~= nil and root.pre_tokenizer ~= json.null then
        local pretok = object(root.pre_tokenizer, "tokenizer.json pre_tokenizer")
        assert(pretok.type == "BertPreTokenizer",
            "tokenizer.json pre_tokenizer type is not supported: " .. tostring(pretok.type))
    end
    if root.decoder ~= nil and root.decoder ~= json.null then
        local decoder = object(root.decoder, "tokenizer.json decoder")
        assert(decoder.type == "WordPiece",
            "tokenizer.json decoder type is not supported: " .. tostring(decoder.type))
        if decoder.prefix ~= nil and decoder.prefix ~= json.null then
            assert(decoder.prefix == "##", "tokenizer.json WordPiece decoder prefix is not supported: "
                .. tostring(decoder.prefix))
        end
        assert(flag(decoder.cleanup, true, "tokenizer.json WordPiece decoder cleanup") == true,
            "tokenizer.json WordPiece decoder cleanup=false is not supported")
    end
    parse_wordpiece_template(root.post_processor, "tokenizer.json post_processor",
        common.final_map, common.named_options)

    local behavior = common.behavior
    local lowercase, strip, chinese = normalizer.lowercase, normalizer.strip_accents,
        normalizer.tokenize_chinese
    if behavior.do_lower_case ~= nil then lowercase = behavior.do_lower_case end
    if behavior.strip_accents ~= nil then strip = behavior.strip_accents end
    if behavior.tokenize_chinese_chars ~= nil then chinese = behavior.tokenize_chinese_chars end
    local max_chars = behavior.max_input_chars_per_word or model_chars or 100
    local resolved = {
        vocab = common.base_tokens, do_lower_case = lowercase, strip_accents = strip,
        tokenize_chinese_chars = chinese, max_input_chars_per_word = max_chars,
        special_tokens = common.special_tokens, added_tokens = common.metadata,
    }
    for role, value in pairs(common.named_options) do resolved[role] = value end
    if behavior.never_split ~= nil then resolved.never_split = behavior.never_split end
    return wordpiece.new_wordpiece(resolved)
end

local function load(directory, path, expected_kind)
    local root = files.decode_json_file(files.read_text(path, "tokenizer.json"), "tokenizer.json")
    object(root, "tokenizer.json")
    if root.version ~= nil and root.version ~= json.null then
        assert(type(root.version) == "string" and root.version ~= "", "tokenizer.json version must be a string")
    end
    for _, option in ipairs({ "padding", "truncation" }) do
        assert(root[option] == nil or root[option] == json.null, "tokenizer.json " .. option .. " is not supported")
    end
    local model = object(root.model, "tokenizer.json model")
    assert(model.type == "BPE" or model.type == "WordPiece",
        "tokenizer.json model type must be BPE or WordPiece: " .. tostring(model.type))
    if expected_kind == "bpe" then
        assert(model.type == "BPE", "tokenizer.json model type must be BPE: " .. tostring(model.type))
    elseif expected_kind == "wordpiece" then
        assert(model.type == "WordPiece",
            "tokenizer.json model type must be WordPiece: " .. tostring(model.type))
    end
    local kind = model.type == "BPE" and "bpe" or "wordpiece"
    local defaults = model.type == "WordPiece" and { "[UNK]", "[SEP]", "[PAD]", "[CLS]", "[MASK]" } or nil
    local common = prepare(directory, root, model, kind, defaults)
    if model.type == "BPE" then return load_bpe(directory, root, model, common) end
    return load_wordpiece(directory, root, model, common)
end

return { load = load }
