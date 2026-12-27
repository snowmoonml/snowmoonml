-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local sentencepiece = require("snowmoon.data.sentencepiece")
local text = require("snowmoon.data.tokenizer.text")
local common = require("snowmoon.data.tokenizer.common")
local files = require("snowmoon.data.tokenizer.files")
local bpe = require("snowmoon.data.tokenizer.bpe")
local wordpiece = require("snowmoon.data.tokenizer.wordpiece")

local new_bpe = bpe.new_bpe
local check_options = common.check_options
local add_special_spec = files.add_special_spec
local all_named_roles = files.all_named_roles
local copy_spec = files.copy_spec
local empty_config_fields = files.empty_config_fields
local file_exists = files.file_exists
local join_path = files.join_path
local load_bpe_merges_file = files.load_bpe_merges_file
local load_bpe_options = files.load_bpe_options
local load_bpe_vocab_file = files.load_bpe_vocab_file
local load_wordpiece_vocab_file = files.load_wordpiece_vocab_file
local merge_config_fields = files.merge_config_fields
local named_role_order = files.named_role_order
local parse_added_tokens_json = files.parse_added_tokens_json
local parse_config_object = files.parse_config_object
local read_optional_json = files.read_optional_json
local validate_behavior = files.validate_behavior
local strip_accents = text.strip_accents
local new_wordpiece = wordpiece.new_wordpiece
local tokenizer_json = require("snowmoon.data.tokenizer.tokenizer_json")

local function load_bpe(vocab_path, merges_path, options)
    options = load_bpe_options(options)
    local vocab = load_bpe_vocab_file(vocab_path)
    local merges = load_bpe_merges_file(merges_path)
    local resolved = {}
    for key, value in pairs(options) do resolved[key] = value end
    resolved.vocab, resolved.merges = vocab, merges
    return new_bpe(resolved)
end

local function load_wordpiece(vocab_path, options)
    options = check_options(options, {
        do_lower_case = true, strip_accents = true, tokenize_chinese_chars = true,
        never_split = true, max_input_chars_per_word = true, unk_token = true, sep_token = true,
        pad_token = true, cls_token = true, mask_token = true, bos_token = true, eos_token = true,
        special_tokens = true, added_tokens = true,
    }, "load_wordpiece")
    local vocab = load_wordpiece_vocab_file(vocab_path)
    local resolved = {}
    for key, value in pairs(options) do resolved[key] = value end
    resolved.vocab = vocab
    return new_wordpiece(resolved)
end

local function load_sentencepiece_pretrained(directory, model_path)
    local base = sentencepiece.load(model_path)
    local config_object = read_optional_json(join_path(directory, "tokenizer_config.json"),
        "tokenizer_config.json")
    local config_fields = config_object
        and parse_config_object(config_object, "tokenizer_config.json", true, true)
        or empty_config_fields()
    local special_map_object = read_optional_json(join_path(directory, "special_tokens_map.json"),
        "special_tokens_map.json")
    local map_fields = special_map_object
        and parse_config_object(special_map_object, "special_tokens_map.json", false)
        or empty_config_fields()
    if config_object ~= nil then
        for _, key in ipairs({ "legacy", "use_default_system_prompt" }) do
            local value = config_object[key]
            if value ~= nil and value ~= json.null then
                assert(type(value) == "boolean",
                    "SentencePiece tokenizer_config.json " .. key .. " must be a boolean")
            end
        end
        local kwargs = config_object.sp_model_kwargs
        if kwargs ~= nil and kwargs ~= json.null then
            assert(type(kwargs) == "table" and getmetatable(kwargs) == json.object,
                "SentencePiece tokenizer_config.json sp_model_kwargs must be an object")
            local count = 0
            for _ in pairs(kwargs) do count = count + 1 end
            assert(count == 0, "SentencePiece tokenizer_config.json sp_model_kwargs are not supported")
        end
        local extra = config_object.extra_ids
        if extra ~= nil and extra ~= json.null then
            assert(type(extra) == "number" and extra >= 0 and extra < 2^53 and extra % 1 == 0,
                "SentencePiece tokenizer_config.json extra_ids must be a non-negative exact integer")
            assert(extra == 0, "SentencePiece tokenizer_config.json extra_ids > 0 is not supported")
        end
    end
    for key in pairs(config_fields.behavior) do
        assert(key == "add_bos_token" or key == "add_eos_token",
            "tokenizer_config.json option is not supported for sentencepiece: " .. key)
    end
    local merged = merge_config_fields(config_fields, map_fields)
    local vocab = base:get_vocab()
    local role_getters = { unk_token = "unk_id", bos_token = "bos_id",
        eos_token = "eos_id", pad_token = "pad_id" }
    for _, role in ipairs(all_named_roles) do
        local spec = merged.named[role]
        if spec ~= nil then
            local getter = role_getters[role]
            local id = getter and base[getter](base) or nil
            if spec == false then
                if getter ~= nil then
                    assert(id == nil,
                        "SentencePiece tokenizer_config.json cannot disable model " .. role)
                end
            elseif id ~= nil then
                assert(spec.content == base:id_to_token(id),
                    "SentencePiece tokenizer_config.json " .. role
                        .. " conflicts with model token: " .. spec.content)
            else
                assert(vocab[spec.content] ~= nil,
                    "SentencePiece tokenizer_config.json " .. role
                        .. " is not in the model vocabulary: " .. spec.content)
            end
        end
    end
    for _, spec in ipairs(merged.additional) do
        assert(vocab[spec.content] ~= nil,
            "SentencePiece additional special token is not in the model vocabulary: " .. spec.content)
    end
    for _, entry in ipairs(config_fields.added_decoder) do
        local internal = entry.id + 1
        local matches = internal <= base:vocab_size()
            and base:id_to_token(internal) == entry.spec.content
        assert(matches, "SentencePiece added_tokens_decoder entry " .. tostring(entry.id)
            .. " does not match model vocabulary")
    end
    local added_object = read_optional_json(join_path(directory, "added_tokens.json"), "added_tokens.json")
    local legacy_added = added_object and parse_added_tokens_json(added_object, "added_tokens.json") or {}
    for content, id in pairs(legacy_added) do
        local internal = id + 1
        local matches = internal <= base:vocab_size()
            and base:id_to_token(internal) == content
        assert(matches, "SentencePiece added_tokens.json entry " .. content
            .. " does not match model vocabulary")
    end
    local add_bos = config_fields.behavior.add_bos_token == true
    local add_eos = config_fields.behavior.add_eos_token == true
    if add_bos then assert(base:bos_id() ~= nil, "SentencePiece add_bos_token requires a BOS control token") end
    if add_eos then assert(base:eos_id() ~= nil, "SentencePiece add_eos_token requires an EOS control token") end
    if not add_bos and not add_eos then return base end
    return sentencepiece.load(model_path, { add_bos_token = add_bos, add_eos_token = add_eos })
end

local function from_pretrained(directory, options)
    assert(type(directory) == "string" and directory ~= "" and not directory:find("\0", 1, true),
        "tokenizer directory must be a non-empty string")
    options = check_options(options, { kind = true }, "from_pretrained")
    local kind = options.kind
    assert(kind == nil or kind == "bpe" or kind == "wordpiece" or kind == "sentencepiece",
        "from_pretrained kind must be 'bpe', 'wordpiece', or 'sentencepiece'")
    local vocab_json_path = join_path(directory, "vocab.json")
    local merges_path = join_path(directory, "merges.txt")
    local vocab_txt_path = join_path(directory, "vocab.txt")
    local sentencepiece_paths = {}
    for _, name in ipairs({ "tokenizer.model", "spiece.model", "sentencepiece.bpe.model",
        "spm.model", "vocabulary.spm" }) do
        local path = join_path(directory, name)
        if file_exists(path) then sentencepiece_paths[#sentencepiece_paths + 1] = path end
    end
    local has_bpe = file_exists(vocab_json_path) and file_exists(merges_path)
    local has_wordpiece = file_exists(vocab_txt_path)
    local has_sentencepiece = #sentencepiece_paths > 0
    local tokenizer_json_path = join_path(directory, "tokenizer.json")
    local has_tokenizer_json = file_exists(tokenizer_json_path)
    if kind == "bpe" then
        if not (file_exists(vocab_json_path) and file_exists(merges_path)) then
            assert(has_tokenizer_json and not has_wordpiece and not has_sentencepiece,
                "missing tokenizer vocab.json in " .. directory)
            return tokenizer_json.load(directory, tokenizer_json_path, "bpe")
        end
    elseif kind == "wordpiece" then
        if not file_exists(vocab_txt_path) then
            assert(has_tokenizer_json and not has_bpe and not has_sentencepiece,
                "missing tokenizer vocab.txt in " .. directory)
            return tokenizer_json.load(directory, tokenizer_json_path, "wordpiece")
        end
    elseif kind == "sentencepiece" then
        assert(#sentencepiece_paths > 0, "missing SentencePiece model file in " .. directory)
        assert(#sentencepiece_paths == 1, "ambiguous SentencePiece model files in " .. directory)
    else
        local categories = 0
        if has_bpe then categories = categories + 1 end
        if has_wordpiece then categories = categories + 1 end
        if has_sentencepiece then categories = categories + 1 end
        if categories > 1 then
            error("ambiguous tokenizer directory " .. directory
                .. "; pass kind='bpe', 'wordpiece', or 'sentencepiece'", 2)
        elseif has_bpe then
            kind = "bpe"
        elseif has_wordpiece then
            kind = "wordpiece"
        elseif has_sentencepiece then
            assert(#sentencepiece_paths == 1, "ambiguous SentencePiece model files in " .. directory)
            kind = "sentencepiece"
        elseif has_tokenizer_json then
            return tokenizer_json.load(directory, tokenizer_json_path)
        else
            error("tokenizer directory " .. directory
                .. " must contain vocab.json and merges.txt or vocab.txt, tokenizer.json, or a SentencePiece .model file", 2)
        end
    end
    if kind == "sentencepiece" then
        return load_sentencepiece_pretrained(directory, sentencepiece_paths[1])
    end
    local base_tokens, base_map
    if kind == "bpe" then
        base_tokens, base_map = load_bpe_vocab_file(vocab_json_path)
    else
        base_tokens = load_wordpiece_vocab_file(vocab_txt_path)
        base_map = {}
        for index, token in ipairs(base_tokens) do base_map[token] = index end
    end

    local config_path = join_path(directory, "tokenizer_config.json")
    local config_object = read_optional_json(config_path, "tokenizer_config.json")
    local config_fields = config_object and parse_config_object(config_object, "tokenizer_config.json", true)
        or empty_config_fields()
    local special_map_object = read_optional_json(join_path(directory, "special_tokens_map.json"),
        "special_tokens_map.json")
    local map_fields = special_map_object and parse_config_object(special_map_object, "special_tokens_map.json", false)
        or empty_config_fields()
    local added_object = read_optional_json(join_path(directory, "added_tokens.json"), "added_tokens.json")
    local legacy_added = added_object and parse_added_tokens_json(added_object, "added_tokens.json") or {}
    local merged = merge_config_fields(config_fields, map_fields)
    validate_behavior(config_fields.behavior, kind)

    local special_specs, special_order = {}, {}
    local special_contents = {}
    local named_options = {}
    local primary_roles = kind == "bpe" and { "unk_token", "bos_token", "eos_token" }
        or { "unk_token", "sep_token", "pad_token", "cls_token", "mask_token", "bos_token", "eos_token" }
    local primary_set = {}
    for _, role in ipairs(primary_roles) do primary_set[role] = true end
    local defaults = kind == "bpe" and {
        unk_token = "<|endoftext|>", bos_token = "<|endoftext|>", eos_token = "<|endoftext|>",
    } or {
        unk_token = "[UNK]", sep_token = "[SEP]", pad_token = "[PAD]",
        cls_token = "[CLS]", mask_token = "[MASK]",
    }
    for _, token in pairs(defaults) do special_contents[token] = true end
    for _, role in ipairs(named_role_order[kind]) do
        local value = merged.named[role]
        if value == false then
            if primary_set[role] then named_options[role] = false end
        elseif value ~= nil then
            local spec = copy_spec(value)
            spec.special = true
            add_special_spec(special_order, special_specs, spec, "special token role " .. role)
            special_contents[spec.content] = true
            if primary_set[role] then named_options[role] = spec.content end
        end
    end
    for _, item in ipairs(merged.additional) do
        local spec = copy_spec(item)
        spec.special = true
        add_special_spec(special_order, special_specs, spec, "special token")
        special_contents[spec.content] = true
    end

    local declared_by_content = {}
    for _, entry in ipairs(config_fields.added_decoder) do
        local spec = copy_spec(entry.spec)
        if special_contents[spec.content] then spec.special = true end
        local existing = declared_by_content[spec.content]
        assert(existing == nil, "duplicate added token definition: " .. spec.content)
        declared_by_content[spec.content] = { id = entry.id, spec = spec }
    end
    for content, id in pairs(legacy_added) do
        local existing = declared_by_content[content]
        if existing then
            assert(existing.id == id, "conflicting added token ID for " .. content)
        else
            local special = special_contents[content] == true
            declared_by_content[content] = {
                id = id,
                spec = {
                    content = content, special = special, normalized = not special,
                    lstrip = false, rstrip = false, single_word = false,
                },
            }
        end
    end

    local declared = {}
    for _, entry in pairs(declared_by_content) do declared[#declared + 1] = entry end
    table.sort(declared, function(left, right)
        if left.id ~= right.id then return left.id < right.id end
        return left.spec.content < right.spec.content
    end)
    local seen_ids, extras = {}, {}
    for _, entry in ipairs(declared) do
        assert(not seen_ids[entry.id], "duplicate added token ID: " .. tostring(entry.id))
        seen_ids[entry.id] = true
        local base_id = base_map[entry.spec.content]
        if base_id then
            assert(entry.id == base_id - 1, ("added token %s has file ID %d, expected %d")
                :format(entry.spec.content, entry.id, base_id - 1))
        else
            assert(entry.id >= #base_tokens, ("added token %s has file ID %d below base vocabulary size %d")
                :format(entry.spec.content, entry.id, #base_tokens))
            extras[#extras + 1] = entry
        end
    end
    local final_tokens, final_map = {}, {}
    for index, token in ipairs(base_tokens) do final_tokens[index], final_map[token] = token, index end
    for index, entry in ipairs(extras) do
        local expected = #base_tokens + index - 1
        assert(entry.id == expected, ("added token %s has file ID %d, expected %d")
            :format(entry.spec.content, entry.id, expected))
        assert(final_map[entry.spec.content] == nil, "duplicate token: " .. entry.spec.content)
        final_tokens[#final_tokens + 1] = entry.spec.content
        final_map[entry.spec.content] = #final_tokens
    end

    local metadata, metadata_by_content = {}, {}
    for _, entry in ipairs(declared) do
        local spec = entry.spec
        if special_contents[spec.content] then spec.special = true end
        metadata[#metadata + 1], metadata_by_content[spec.content] = spec, spec
    end
    for _, item in ipairs(special_order) do
        local existing = metadata_by_content[item.content]
        if existing then
            existing.special = true
        else
            local spec = copy_spec(item)
            spec.special = true
            if final_map[spec.content] == nil then
                final_tokens[#final_tokens + 1] = spec.content
                final_map[spec.content] = #final_tokens
            end
            metadata[#metadata + 1], metadata_by_content[spec.content] = spec, spec
        end
    end
    local special_tokens = {}
    for index, item in ipairs(special_order) do special_tokens[index] = item.content end

    local resolved = { vocab = final_tokens, special_tokens = special_tokens, added_tokens = metadata }
    for role, value in pairs(named_options) do resolved[role] = value end
    local behavior = config_fields.behavior
    if kind == "bpe" then
        for _, key in ipairs({ "byte_level", "lowercase", "add_prefix_space", "add_bos_token", "add_eos_token" }) do
            if behavior[key] ~= nil then resolved[key] = behavior[key] end
        end
        local merges = load_bpe_merges_file(merges_path)
        resolved.merges = merges
        return new_bpe(resolved)
    end
    for _, key in ipairs({ "do_lower_case", "strip_accents", "tokenize_chinese_chars",
        "max_input_chars_per_word" }) do
        if behavior[key] ~= nil then resolved[key] = behavior[key] end
    end
    if behavior.never_split then
        local never_split = {}
        for index, token in ipairs(behavior.never_split) do never_split[index] = token end
        resolved.never_split = never_split
    end
    return new_wordpiece(resolved)
end

return {
    from_pretrained = from_pretrained,
    load_bpe = load_bpe,
    load_sentencepiece_pretrained = load_sentencepiece_pretrained,
    load_wordpiece = load_wordpiece,
}
