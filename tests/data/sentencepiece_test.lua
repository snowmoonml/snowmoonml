-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local T = sm.tokenizer
local fixture = require("tests.fixtures.sentencepiece")
local other_fixture = require("tests.fixtures.sentencepiece_models")
local batch_fixture = require("tests.fixtures.sentencepiece_batch")
local nbest_fixture = require("tests.fixtures.sentencepiece_nbest")
local offsets_fixture = require("tests.fixtures.sentencepiece_offsets")
local denorm_fixture = require("tests.fixtures.sentencepiece_denormalizer")
local sampling_fixture = require("tests.fixtures.sentencepiece_sampling")
local training_fixture = require("tests.fixtures.sentencepiece_training")
local unigram_training_fixture = require("tests.fixtures.sentencepiece_unigram_training")
local serialization_fixture = require("tests.fixtures.sentencepiece_serialization")
local custom_normalizer_fixture = require("tests.fixtures.sentencepiece_custom_normalizer")
local trainer_inputs_fixture = require("tests.fixtures.sentencepiece_trainer_inputs")
local auto_coverage_fixture = require("tests.fixtures.sentencepiece_auto_coverage")
local unigram_auto_coverage_fixture = require("tests.fixtures.sentencepiece_unigram_auto_coverage")
local normalizer_names_fixture = require("tests.fixtures.sentencepiece_normalizer_names")
local charsmap = require("snowmoon.data.sentencepiece.charsmap")
local sp_format = require("snowmoon.data.sentencepiece.format")

local device = (arg and arg[1]) or "cpu"
assert(device == "cpu" or device == "cuda", "SentencePiece test device must be cpu or cuda")

local function list_equal(actual, expected, label)
    assert(#actual == #expected, label .. " length: expected " .. #expected .. ", got " .. #actual)
    for index = 1, #expected do
        assert(actual[index] == expected[index],
            ("%s[%d]: expected %s, got %s"):format(label, index, tostring(expected[index]), tostring(actual[index])))
    end
end

local function write_file(path, content)
    local file = assert(io.open(path, "wb"))
    assert(file:write(content))
    file:close()
end

local function pb_varint(value)
    local bytes = {}
    repeat
        local byte = value % 128
        value = math.floor(value / 128)
        if value > 0 then byte = byte + 128 end
        bytes[#bytes + 1] = string.char(byte)
    until value == 0
    return table.concat(bytes)
end

local function pb_len(field, payload)
    return pb_varint(field * 8 + 2) .. pb_varint(#payload) .. payload
end

local function pb_var(field, value)
    return pb_varint(field * 8) .. pb_varint(value)
end

local function pb_float(field, raw)
    return pb_varint(field * 8 + 5) .. raw
end

local function piece_message(piece, kind, score_raw)
    return pb_len(1, piece) .. pb_float(2, score_raw or "\0\0\0\0") .. pb_var(3, kind or 1)
end

local function raw_model(parts)
    local chunks = {}
    for _, piece in ipairs(parts.pieces or {}) do chunks[#chunks + 1] = pb_len(1, piece) end
    if parts.trainer ~= nil then chunks[#chunks + 1] = pb_len(2, parts.trainer) end
    if parts.normalizer ~= nil then chunks[#chunks + 1] = pb_len(3, parts.normalizer) end
    if parts.denormalizer ~= nil then chunks[#chunks + 1] = pb_len(5, parts.denormalizer) end
    return table.concat(chunks)
end

local loaded_models = {}
local function check_models(models)
    for _, model in ipairs(models) do
        local tokenizer = T.load_sentencepiece(model.path)
        loaded_models[model.name] = tokenizer
        assert(tokenizer:state_dict().trainer.model_type == (model.model_type or "unigram"),
            "SentencePiece model type " .. model.name)
        assert(tokenizer:vocab_size() == model.vocab_size, "SentencePiece vocab size " .. model.name)
        for index = 1, model.vocab_size do
            assert(tokenizer:id_to_token(index) == model.pieces[index], "SentencePiece piece " .. model.name)
            assert(math.abs(tokenizer:piece_score(index) - model.scores[index]) <= 1e-6,
                "SentencePiece score " .. model.name)
            local kind = model.types[index]
            assert(tokenizer["is_" .. kind](tokenizer, index), "SentencePiece piece type " .. model.name .. ":" .. kind)
            assert(tokenizer:token_to_id(model.pieces[index]) == index, "SentencePiece token lookup " .. model.name)
        end
        local vocab = tokenizer:get_vocab()
        local entries = 0
        for token, id in pairs(vocab) do
            entries = entries + 1
            assert(tokenizer:id_to_token(id) == token and tokenizer:token_to_id(token) == id)
        end
        assert(entries == model.vocab_size, "SentencePiece vocab entries " .. model.name)
        assert((tokenizer:unk_id() or 0) - 1 == model.unk_id, "SentencePiece unk_id " .. model.name)
        assert((tokenizer:bos_id() or 0) - 1 == model.bos_id, "SentencePiece bos_id " .. model.name)
        assert((tokenizer:eos_id() or 0) - 1 == model.eos_id, "SentencePiece eos_id " .. model.name)
        assert((tokenizer:pad_id() or 0) - 1 == model.pad_id, "SentencePiece pad_id " .. model.name)
        for _, case in ipairs(model.cases) do
            local expected_ids = {}
            for index, value in ipairs(case.ids) do expected_ids[index] = value + 1 end
            list_equal(tokenizer:encode(case.text), expected_ids, "SentencePiece ids " .. model.name)
            list_equal(tokenizer:tokenize(case.text), case.tokens, "SentencePiece tokens " .. model.name)
            assert(tokenizer:decode(tokenizer:encode(case.text)) == case.decode, "SentencePiece decode " .. model.name)
            assert(tokenizer:normalize(case.text) == case.normalized, "SentencePiece normalize " .. model.name)
            local expected_bos = {}
            for index, value in ipairs(case.bos_eos_ids) do expected_bos[index] = value + 1 end
            list_equal(tokenizer:encode(case.text, { add_bos = true, add_eos = true }), expected_bos,
                "SentencePiece bos/eos ids " .. model.name)
            list_equal(tokenizer:encode_batch({ case.text })[1], expected_ids, "SentencePiece encode_batch " .. model.name)
        end
        list_equal(tokenizer:decode_batch({ tokenizer:encode("hello world") }),
            { tokenizer:decode(tokenizer:encode("hello world")) }, "SentencePiece decode_batch " .. model.name)
        list_equal(tokenizer:batch_decode({ tokenizer:encode("hello world") }),
            { tokenizer:decode(tokenizer:encode("hello world")) }, "SentencePiece batch_decode " .. model.name)
        list_equal(tokenizer:tokenize_batch({ "hello world" })[1], tokenizer:tokenize("hello world"),
            "SentencePiece tokenize_batch " .. model.name)
        local sp_ids = tokenizer:encode("hello world")
        local sp_tensor = sm.indices(sp_ids, { #sp_ids }, { dtype = "int64", device = device })
        assert(tokenizer:decode(sp_tensor) == tokenizer:decode(sp_ids),
            "SentencePiece decode tensor IDs " .. model.name)
        list_equal(tokenizer:decode_batch(sm.indices(sp_ids, { 1, #sp_ids }, { dtype = "int64", device = device })),
            { tokenizer:decode(sp_ids) }, "SentencePiece decode_batch tensor IDs " .. model.name)
        list_equal(tokenizer:convert_ids_to_tokens(sp_tensor), tokenizer:convert_ids_to_tokens(sp_ids),
            "SentencePiece convert_ids_to_tokens tensor " .. model.name)
        assert(tokenizer:decode({ tokenizer:unk_id() }) == model.unk_surface, "SentencePiece unk surface " .. model.name)
        assert(tokenizer:decode({ tokenizer:bos_id(), tokenizer:eos_id() }) == model.control_decode,
            "SentencePiece control decode " .. model.name)
    end
end
check_models(fixture.models)
check_models(other_fixture.models)
check_models(denorm_fixture.models)

-- Special token wrappers, options, truncation, unknown skipping, byte fallback, and suffix models.
local identity = loaded_models.identity
local content = identity:encode("hello world")
local wrapped = identity:encode("hello world", { add_bos = true, add_eos = true })
assert(wrapped[1] == identity:bos_id() and wrapped[#wrapped] == identity:eos_id())
assert(#wrapped == #content + 2)
local configured = T.load_sentencepiece(fixture.models[1].path, { add_bos_token = true, add_eos_token = true })
list_equal(configured:encode("hello world"), wrapped, "configured SentencePiece bos/eos")
list_equal(configured:encode("hello world", { add_special_tokens = false }), content,
    "configured SentencePiece add_special_tokens=false")
assert(#configured:encode("hello world", { add_bos = false }) == #content + 1)
local truncated = identity:encode("hello world", { add_bos = true, add_eos = true, max_length = 3 })
list_equal(truncated, { identity:bos_id(), content[1], identity:eos_id() }, "SentencePiece truncation")
local untruncated = identity:encode("hello world", { add_bos = true, add_eos = true, max_length = 3,
    truncation = false })
list_equal(untruncated, wrapped, "SentencePiece truncation=false")
check.fails("SentencePiece encode max_length is smaller than the added special tokens", function()
    identity:encode("hello", { add_bos = true, add_eos = true, max_length = 1 })
end)
assert(identity:decode({ identity:unk_id() }, { skip_special_tokens = true }) == "")
assert(identity:decode({ identity:bos_id(), identity:unk_id(), identity:eos_id() },
    { skip_special_tokens = true }) == "")

local byte_tokenizer = loaded_models.byte
local byte_ids = byte_tokenizer:encode("😀")
assert(#byte_ids == 5, "SentencePiece byte fallback emoji byte count")
for index = 2, 5 do assert(byte_tokenizer:is_byte(byte_ids[index]), "byte fallback emits byte pieces") end
assert(byte_tokenizer:decode(byte_ids) == "😀", "byte fallback round trip")
local ff = byte_tokenizer:token_to_id("<0xFF>")
local fe = byte_tokenizer:token_to_id("<0xFE>")
assert(byte_tokenizer:decode({ ff, fe }) == "\239\191\189\239\191\189", "invalid byte fallback replacement")

local nfkc = loaded_models.nfkc
assert(nfkc:is_user_defined(nfkc:token_to_id("ﬁle")), "SentencePiece user-defined piece")
assert(nfkc:decode({ nfkc:unk_id() }) == "<?>", "custom unk_surface")
list_equal(nfkc:convert_tokens_to_ids({ "<pad>", "missing" }),
    { nfkc:pad_id(), nfkc:unk_id() }, "SentencePiece unknown token fallback")
list_equal(nfkc:convert_ids_to_tokens({ nfkc:bos_id(), nfkc:eos_id() }),
    { "<s>", "</s>" }, "SentencePiece convert_ids_to_tokens")
assert(loaded_models.suffix:decode(loaded_models.suffix:encode("hello world")) == "hello world ",
    "SentencePiece suffix whitespace decode")
assert(loaded_models.suffix:normalize("hello world") == "hello" .. "\226\150\129" .. "world\226\150\129")

-- State serialization, reconstruction, checkpoint restore, and isolation.
local identity_state = identity:state_dict()
assert(identity_state.kind == "SentencePiece" and identity_state.format == 1)
local rebuilt_identity = T.SentencePiece(identity_state)
list_equal(rebuilt_identity:encode("hello world"), content, "SentencePiece state reconstruction")
identity_state.pieces[1] = "changed"
assert(identity:id_to_token(1) == "<pad>", "SentencePiece state arrays must be copied")
local nfkc_state = nfkc:state_dict()
local target = T.SentencePiece(identity:state_dict())
local checkpoint_path = os.tmpname()
sm.checkpoint.save(checkpoint_path, { tokenizer = nfkc }, { overwrite = true })
sm.checkpoint.load(checkpoint_path, { tokenizer = target })
os.remove(checkpoint_path)
assert(target:vocab_size() == nfkc:vocab_size())
list_equal(target:encode("ﬁle ﬂow ＡＢＣ"), nfkc:encode("ﬁle ﬂow ＡＢＣ"),
    "SentencePiece checkpoint restore tokens")
assert(target:decode(target:encode("ﬁle ﬂow ＡＢＣ")) == nfkc:decode(nfkc:encode("ﬁle ﬂow ＡＢＣ")))
assert(target:normalize("ﬁle ﬂow ＡＢＣ") == nfkc:normalize("ﬁle ﬂow ＡＢＣ"))
assert(target:state_dict().normalizer.precompiled_charsmap == nfkc_state.normalizer.precompiled_charsmap)

-- BPE, WORD, and CHAR model state reconstruction and checkpoint restore ------
for _, name in ipairs({ "bpe", "word", "char", "bpe_byte" }) do
    local tokenizer = loaded_models[name]
    local state = tokenizer:state_dict()
    assert(state.trainer.model_type == name:gsub("_byte$", ""), "SentencePiece model type " .. name)
    local rebuilt = T.SentencePiece(state)
    local sample = name == "bpe_byte" and "😀 snow" or "the quick brown fox"
    list_equal(rebuilt:encode(sample), tokenizer:encode(sample), "SentencePiece state encode " .. name)
    list_equal(rebuilt:tokenize(sample), tokenizer:tokenize(sample), "SentencePiece state tokens " .. name)
    assert(rebuilt:decode(rebuilt:encode(sample)) == tokenizer:decode(tokenizer:encode(sample)),
        "SentencePiece state decode " .. name)
    state.pieces[1] = "changed"
    assert(tokenizer:id_to_token(1) ~= "changed", "SentencePiece state copy " .. name)
end
local bpe_target = T.SentencePiece(identity:state_dict())
local bpe_checkpoint_path = os.tmpname()
sm.checkpoint.save(bpe_checkpoint_path, { tokenizer = loaded_models.bpe }, { overwrite = true })
sm.checkpoint.load(bpe_checkpoint_path, { tokenizer = bpe_target })
os.remove(bpe_checkpoint_path)
assert(bpe_target:state_dict().trainer.model_type == "bpe")
list_equal(bpe_target:encode("hello snow moon"), loaded_models.bpe:encode("hello snow moon"),
    "SentencePiece BPE checkpoint restore")

-- SentencePiece unk_piece extra encode/tokenize option ------------------------
local S = "\226\150\129"
local sp_bpe = loaded_models.bpe
local sp_word = loaded_models.word
local sp_char = loaded_models.char
local sp_byte_bpe = loaded_models.bpe_byte
local unknown_text = "\240\159\152\128 snow"
list_equal(sp_bpe:tokenize(unknown_text), { S, "\240\159\152\128", S .. "snow" },
    "SentencePiece default unknown token surface")
list_equal(sp_bpe:tokenize(unknown_text, { unk_piece = true }), { S, "<unk>", S .. "snow" },
    "SentencePiece bpe unk_piece tokens")
list_equal(sp_word:tokenize("unknown xyz", { unk_piece = true }), { "<unk>" },
    "SentencePiece word unk_piece tokenization")
list_equal(sp_char:tokenize(unknown_text, { unk_piece = true }),
    { S, "<unk>", S, "s", "n", "o", "w" }, "SentencePiece char unk_piece tokens")
list_equal(sp_byte_bpe:tokenize(unknown_text, { unk_piece = true }),
    { S, "<0xF0>", "<0x9F>", "<0x98>", "<0x80>", S .. "snow" },
    "SentencePiece byte fallback ignores unk_piece surface override")
for _, tokenizer in ipairs({ sp_bpe, sp_word, sp_char, sp_byte_bpe }) do
    list_equal(tokenizer:encode(unknown_text, { unk_piece = true }), tokenizer:encode(unknown_text),
        "SentencePiece unk_piece leaves encoded IDs unchanged")
end
list_equal(sp_bpe:encode_batch({ unknown_text }, { unk_piece = true })[1], sp_bpe:encode(unknown_text),
    "SentencePiece legacy encode_batch accepts unk_piece")
list_equal(sp_bpe:tokenize(unknown_text, { unk_piece = false }), sp_bpe:tokenize(unknown_text),
    "SentencePiece unk_piece=false keeps default tokenization")
check.fails("unknown SentencePiece tokenize option: typo", function()
    sp_bpe:tokenize("hello", { typo = true })
end)
check.fails("SentencePiece tokenize unk_piece must be a boolean", function()
    sp_bpe:tokenize("hello", { unk_piece = 1 })
end)
check.fails("SentencePiece encode unk_piece must be a boolean", function()
    sp_bpe:encode("hello", { unk_piece = "yes" })
end)
check.fails("unknown SentencePiece encode_batch option: unk_piece", function()
    sp_bpe:encode_batch({ "hello" }, { padding = false, unk_piece = true })
end)
local reverse_text = "hello snow moon"
local forward_ids = sp_bpe:encode(reverse_text)
local forward_tokens = sp_bpe:tokenize(reverse_text)
local reversed_ids, reversed_tokens = {}, {}
for index = 1, #forward_ids do
    reversed_ids[index] = forward_ids[#forward_ids - index + 1]
    reversed_tokens[index] = forward_tokens[#forward_tokens - index + 1]
end
list_equal(sp_bpe:tokenize(reverse_text, { reverse = true }), reversed_tokens,
    "SentencePiece tokenize reverse option")
list_equal(sp_bpe:encode(reverse_text, { reverse = true }), reversed_ids,
    "SentencePiece encode reverse option")
list_equal(sp_bpe:encode(unknown_text, { unk_piece = true, reverse = true }),
    sp_bpe:encode(unknown_text, { reverse = true }),
    "SentencePiece unk_piece does not change reversed IDs")
list_equal(sp_bpe:tokenize(unknown_text, { unk_piece = true, reverse = true }),
    { S .. "snow", "<unk>", S }, "SentencePiece unk_piece and reverse tokens")
local wrapped_reverse = sp_bpe:encode(reverse_text,
    { add_bos = true, add_eos = true, reverse = true })
local expected_wrapped_reverse = { sp_bpe:bos_id() }
for _, id in ipairs(reversed_ids) do expected_wrapped_reverse[#expected_wrapped_reverse + 1] = id end
expected_wrapped_reverse[#expected_wrapped_reverse + 1] = sp_bpe:eos_id()
list_equal(wrapped_reverse, expected_wrapped_reverse,
    "SentencePiece reverse applies before BOS/EOS wrappers")
local limited_reverse = sp_bpe:encode(reverse_text, { max_length = 2, reverse = true })
list_equal(limited_reverse, { reversed_ids[1], reversed_ids[2] },
    "SentencePiece reverse applies before truncation")
list_equal(sp_bpe:encode_batch({ reverse_text }, { reverse = true })[1], reversed_ids,
    "SentencePiece legacy encode_batch accepts reverse")
check.fails("SentencePiece tokenize reverse must be a boolean", function()
    sp_bpe:tokenize("hello", { reverse = 1 })
end)
check.fails("SentencePiece encode reverse must be a boolean", function()
    sp_bpe:encode("hello", { reverse = "yes" })
end)
check.fails("unknown SentencePiece encode_batch option: reverse", function()
    sp_bpe:encode_batch({ "hello" }, { padding = false, reverse = true })
end)


-- SentencePiece encode_with_offsets alignment --------------------------------
for _, case in ipairs(offsets_fixture.cases) do
    local tokenizer = T.load_sentencepiece("tests/fixtures/tokenizer/sentencepiece/" .. case.model)
    local got = tokenizer:encode_with_offsets(case.text)
    list_equal(got.ids, case.expected.ids, "SentencePiece offsets ids " .. case.name)
    list_equal(got.tokens, case.expected.tokens, "SentencePiece offsets tokens " .. case.name)
    assert(#got.offsets == #case.expected.offsets, "SentencePiece offsets count " .. case.name)
    for index = 1, #case.expected.offsets do
        local expected = case.expected.offsets[index]
        assert(got.offsets[index].begin_offset == expected[1]
            and got.offsets[index].end_offset == expected[2],
            ("SentencePiece offsets %s[%d]: expected (%d,%d), got (%s,%s)"):format(
                case.name, index, expected[1], expected[2],
                tostring(got.offsets[index].begin_offset), tostring(got.offsets[index].end_offset)))
    end
end
local offset_identity = loaded_models.identity
local wrapped_offsets = offset_identity:encode_with_offsets("hello world",
    { add_bos = true, add_eos = true, reverse = true })
list_equal(wrapped_offsets.ids, { offset_identity:bos_id(), 21, 5, 14, offset_identity:eos_id() },
    "SentencePiece offsets wrappers/reverse ids")
list_equal(wrapped_offsets.tokens, { "<s>", "world", S, S .. "hello", "</s>" },
    "SentencePiece offsets wrappers/reverse tokens")
local expected_wrapped_offsets = { { 0, 0 }, { 6, 11 }, { 5, 6 }, { 0, 5 }, { 11, 11 } }
for index = 1, #expected_wrapped_offsets do
    assert(wrapped_offsets.offsets[index].begin_offset == expected_wrapped_offsets[index][1]
        and wrapped_offsets.offsets[index].end_offset == expected_wrapped_offsets[index][2],
        "SentencePiece offsets wrappers/reverse " .. index)
end
local limited_offsets = offset_identity:encode_with_offsets("hello world", { max_length = 2 })
list_equal(limited_offsets.ids, { 14, 5 }, "SentencePiece offsets max_length ids")
list_equal(limited_offsets.tokens, { S .. "hello", S }, "SentencePiece offsets max_length tokens")
assert(#limited_offsets.offsets == 2 and limited_offsets.offsets[2].end_offset == 6,
    "SentencePiece offsets max_length truncation")
local empty_offsets = offset_identity:encode_with_offsets("", { add_bos = true, add_eos = true })
list_equal(empty_offsets.ids, { offset_identity:bos_id(), offset_identity:eos_id() },
    "SentencePiece offsets empty wrappers")
assert(empty_offsets.normalized == "" and #empty_offsets.offsets == 2
    and empty_offsets.offsets[1].begin_offset == 0 and empty_offsets.offsets[2].end_offset == 0,
    "SentencePiece offsets empty metadata")
local unk_offsets = offset_identity:encode_with_offsets(unknown_text, { unk_piece = true,
    reverse = true })
local unk_forward = offset_identity:tokenize(unknown_text, { unk_piece = true })
local expected_unk_reversed = {}
for index = 1, #unk_forward do expected_unk_reversed[index] = unk_forward[#unk_forward - index + 1] end
list_equal(unk_offsets.tokens, expected_unk_reversed,
    "SentencePiece offsets unk_piece/reverse tokens")
local unk_index
for index = 1, #unk_offsets.tokens do
    if unk_offsets.tokens[index] == "<unk>" then unk_index = index; break end
end
assert(unk_index ~= nil and unk_offsets.offsets[unk_index].begin_offset == 0
    and unk_offsets.offsets[unk_index].end_offset == 1,
    "SentencePiece offsets unk_piece span")
check.fails("unknown SentencePiece encode_with_offsets option: typo", function()
    offset_identity:encode_with_offsets("hello", { typo = true })
end)
check.fails("SentencePiece encode_with_offsets add_bos must be a boolean", function()
    offset_identity:encode_with_offsets("hello", { add_bos = 1 })
end)
check.fails("SentencePiece encode_with_offsets max_length must be a positive exact integer", function()
    offset_identity:encode_with_offsets("hello", { max_length = 0 })
end)
check.fails("SentencePiece encode_with_offsets expects a string", function()
    offset_identity:encode_with_offsets(1)
end)
check.fails("SentencePiece encode_with_offsets options must be a table", function()
    offset_identity:encode_with_offsets("hello", 1)
end)

-- SentencePiece Unigram N-best decoding ---------------------------------------
for _, case in ipairs(nbest_fixture.cases) do
    local tokenizer = T.load_sentencepiece("tests/fixtures/tokenizer/sentencepiece/" .. case.model)
    local results = tokenizer:nbest(case.text, case.options)
    assert(#results == #case.expected, "SentencePiece nbest count " .. case.name)
    for index = 1, #case.expected do
        local got, expected = results[index], case.expected[index]
        list_equal(got.ids, expected.ids, "SentencePiece nbest ids " .. case.name .. "[" .. index .. "]")
        list_equal(got.tokens, expected.tokens,
            "SentencePiece nbest tokens " .. case.name .. "[" .. index .. "]")
        assert(math.abs(got.score - expected.score) < 1e-4,
            ("SentencePiece nbest score %s[%d]: expected %.8f, got %.8f"):format(
                case.name, index, expected.score, got.score))
    end
end
local nbest_identity = loaded_models.identity
check.fails("unknown SentencePiece nbest option: typo", function()
    nbest_identity:nbest("hello", { typo = true })
end)
check.fails("SentencePiece nbest_size must be an integer in [1, 512]", function()
    nbest_identity:nbest("hello", { nbest_size = 0 })
end)
check.fails("SentencePiece nbest_size must be an integer in [1, 512]", function()
    nbest_identity:nbest("hello", { nbest_size = 513 })
end)
check.fails("SentencePiece nbest_size must be an integer in [1, 512]", function()
    nbest_identity:nbest("hello", { nbest_size = 1.5 })
end)
check.fails("SentencePiece nbest add_bos must be a boolean", function()
    nbest_identity:nbest("hello", { add_bos = 1 })
end)
check.fails("SentencePiece nbest reverse must be a boolean", function()
    nbest_identity:nbest("hello", { reverse = "yes" })
end)
check.fails("SentencePiece NBestEncode is not available for the current model", function()
    loaded_models.bpe:nbest("hello", { nbest_size = 2 })
end)
check.fails("SentencePiece NBestEncode is not available for the current model", function()
    loaded_models.word:nbest("hello", { nbest_size = 2 })
end)
check.fails("SentencePiece NBestEncode is not available for the current model", function()
    loaded_models.char:nbest("hello", { nbest_size = 2 })
end)
check.fails("SentencePiece nbest expects a string", function()
    nbest_identity:nbest(1)
end)
check.fails("SentencePiece nbest options must be a table", function()
    nbest_identity:nbest("hello", 1)
end)
local no_bos_state = nbest_identity:state_dict()
no_bos_state.trainer.bos_piece = "<missing>"
local no_bos_nbest = T.SentencePiece(no_bos_state)
check.fails("SentencePiece bos_token is not in vocabulary", function()
    no_bos_nbest:nbest("hello", { add_bos = true, nbest_size = 2 })
end)

-- Structured SentencePiece encode_batch: padding, masks, truncation, tensors --
local function copy_options(options)
    if options == nil then return nil end
    local result = {}
    for key, value in pairs(options) do
        if type(value) == "table" then
            result[key] = copy_options(value)
        else
            result[key] = value
        end
    end
    return result
end
for _, case in ipairs(batch_fixture.cases) do
    local model_path = "tests/fixtures/tokenizer/sentencepiece/" .. case.model
    local tokenizer = T.load_sentencepiece(model_path, case.load_options)
    local batch = tokenizer:encode_batch(case.texts, case.options)
    assert(#batch.input_ids == #case.input_ids, "SentencePiece batch rows " .. case.name)
    for row = 1, #case.input_ids do
        list_equal(batch.input_ids[row], case.input_ids[row], "SentencePiece batch input_ids " .. case.name)
        list_equal(batch.attention_mask[row], case.attention_mask[row],
            "SentencePiece batch attention_mask " .. case.name)
        list_equal(batch.token_type_ids[row], case.token_type_ids[row],
            "SentencePiece batch token_type_ids " .. case.name)
    end
    if case.options.padding ~= false then
        local tensor_options = copy_options(case.options)
        tensor_options.return_tensors = "tensor"
        tensor_options.device = device
        local tensor_batch = tokenizer:encode_batch(case.texts, tensor_options)
        local width = #case.input_ids[1]
        assert(tensor_batch.input_ids:shape()[1] == #case.texts and tensor_batch.input_ids:shape()[2] == width,
            "SentencePiece batch tensor shape " .. case.name)
        assert(tensor_batch.input_ids:dtype() == "int64" and tensor_batch.input_ids:device() == device,
            "SentencePiece batch tensor contract " .. case.name)
        local expected_flat, mask_flat, type_flat = {}, {}, {}
        for row = 1, #case.input_ids do
            for column = 1, width do
                expected_flat[#expected_flat + 1] = case.input_ids[row][column]
                mask_flat[#mask_flat + 1] = case.attention_mask[row][column]
                type_flat[#type_flat + 1] = case.token_type_ids[row][column]
            end
        end
        list_equal(tensor_batch.input_ids:to_table({ flat = true }), expected_flat,
            "SentencePiece batch tensor ids " .. case.name)
        list_equal(tensor_batch.attention_mask:to_table({ flat = true }), mask_flat,
            "SentencePiece batch tensor mask " .. case.name)
        list_equal(tensor_batch.token_type_ids:to_table({ flat = true }), type_flat,
            "SentencePiece batch tensor types " .. case.name)
    end
end
local batch_bpe = T.load_sentencepiece("tests/fixtures/tokenizer/sentencepiece/bpe.model")
check.fails("SentencePiece encode_batch expects at least one text", function()
    batch_bpe:encode_batch({}, { padding = false })
end)
check.fails("SentencePiece encode_batch padding requires pad_token_id or a pad_token in the vocabulary", function()
    batch_bpe:encode_batch({ "hello" }, { padding = "longest" })
end)
check.fails("SentencePiece encode_batch cannot return tensors for variable-length sequences; enable padding", function()
    batch_bpe:encode_batch({ "hello", "hello snow moon" }, { return_tensors = "tensor", device = device })
end)
check.fails("unknown SentencePiece encode_batch option: typo", function()
    batch_bpe:encode_batch({ "hello" }, { padding = false, typo = true })
end)

-- SentencePiece denormalizer decode, state, and checkpoint -------------------
local denormalizer = loaded_models.denormalizer
assert(denormalizer:normalize("hello world") == loaded_models.identity:normalize("hello world"),
    "denormalizer leaves normalize unchanged")
assert(denormalizer:decode(denormalizer:encode("hello world")) == "heLLO_wOrld",
    "SentencePiece denormalizer apply on decode")
local denorm_state = denormalizer:state_dict()
assert(denorm_state.denormalizer ~= nil and denorm_state.denormalizer.precompiled_charsmap ~= "",
    "SentencePiece state stores denormalizer")
local denorm_rebuilt = T.SentencePiece(denorm_state)
assert(denorm_rebuilt:decode(denorm_rebuilt:encode("hello snow moon")) == "heLLO_snOw_mOOn",
    "SentencePiece denormalizer state reconstruction")
denorm_state.denormalizer.precompiled_charsmap = "changed"
assert(denormalizer:state_dict().denormalizer.precompiled_charsmap ~= "changed",
    "SentencePiece denormalizer state copy")
local denorm_checkpoint_path = os.tmpname()
sm.checkpoint.save(denorm_checkpoint_path, { tokenizer = denormalizer }, { overwrite = true })
local denorm_target = T.SentencePiece(identity:state_dict())
sm.checkpoint.load(denorm_checkpoint_path, { tokenizer = denorm_target })
os.remove(denorm_checkpoint_path)
assert(denorm_target:decode(denorm_target:encode("hello world")) == "heLLO_wOrld",
    "SentencePiece denormalizer checkpoint restore")
check.fails("unknown SentencePiece denormalizer state field: extra", function()
    local state = denormalizer:state_dict()
    state.denormalizer.extra = true
    T.SentencePiece(state)
end)
check.fails("SentencePiece denormalizer state field add_dummy_prefix must be a boolean", function()
    local state = denormalizer:state_dict()
    state.denormalizer.add_dummy_prefix = 1
    T.SentencePiece(state)
end)

-- Validation and malformed model errors.
local tmp = os.tmpname()
write_file(tmp, raw_model({ pieces = { piece_message("a", 1) }, trainer = pb_var(3, 5) }))
check.fails("SentencePiece model_type is invalid: 5", function() T.load_sentencepiece(tmp) end)
write_file(tmp, raw_model({ pieces = { piece_message("a", 1), piece_message("a", 1) } }))
check.fails("SentencePiece piece is already defined: a", function() T.load_sentencepiece(tmp) end)
write_file(tmp, raw_model({ pieces = { piece_message("a", 1) } }))
check.fails("SentencePiece unk is not defined", function() T.load_sentencepiece(tmp) end)
write_file(tmp, raw_model({ pieces = { piece_message("", 1), piece_message("<unk>", 2) } }))
check.fails("SentencePiece piece must not be empty", function() T.load_sentencepiece(tmp) end)
write_file(tmp, raw_model({ pieces = { piece_message("a", 1) .. pb_len(2, "not-float") } }))
check.fails("SentencePiece piece score has wrong wire type", function() T.load_sentencepiece(tmp) end)
write_file(tmp, raw_model({ pieces = { piece_message("a", 1, string.char(0, 0, 192, 127)), piece_message("<unk>", 2) } }))
check.fails("SentencePiece piece score must be finite", function() T.load_sentencepiece(tmp) end)
write_file(tmp, raw_model({ pieces = { piece_message("a", 1), piece_message("<unk>", 2) },
    normalizer = pb_len(2, "bad") }))
check.fails("SentencePiece precompiled_charsmap is truncated", function() T.load_sentencepiece(tmp) end)
write_file(tmp, raw_model({ pieces = { piece_message("a", 1), piece_message("<unk>", 2) },
    denormalizer = pb_len(2, "bad") }))
check.fails("SentencePiece precompiled_charsmap is truncated", function() T.load_sentencepiece(tmp) end)
write_file(tmp, "\255")
check.fails("SentencePiece protobuf varint", function() T.load_sentencepiece(tmp) end)
write_file(tmp, string.char(7 * 8 + 3, 0))
check.fails("unsupported SentencePiece protobuf wire type", function() T.load_sentencepiece(tmp) end)
os.remove(tmp)
check.fails("could not read SentencePiece model", function() T.load_sentencepiece("/no/such/model.model") end)
check.fails("SentencePiece model path must be a non-empty string", function() T.load_sentencepiece("") end)
check.fails("unknown SentencePiece load option", function()
    T.load_sentencepiece(fixture.models[1].path, { typo = true })
end)
check.fails("SentencePiece add_bos_token must be a boolean", function()
    T.load_sentencepiece(fixture.models[1].path, { add_bos_token = 1 })
end)
local missing_bos_state = identity:state_dict()
missing_bos_state.trainer.bos_piece = "<missing>"
local missing_bos = T.SentencePiece(missing_bos_state)
assert(missing_bos:bos_id() == nil)
check.fails("SentencePiece add_bos_token requires a BOS control token", function()
    local state = identity:state_dict()
    state.trainer.bos_piece = "<missing>"
    state.add_bos_token = true
    T.SentencePiece(state)
end)
check.fails("SentencePiece bos_token is not in vocabulary", function()
    missing_bos:encode("hello", { add_bos = true })
end)

check.fails("unknown SentencePiece encode option", function() identity:encode("hello", { typo = true }) end)
check.fails("SentencePiece encode max_length must be a positive", function()
    identity:encode("hello", { max_length = 0 })
end)
check.fails("SentencePiece encode truncation must be a boolean", function()
    identity:encode("hello", { max_length = 2, truncation = "no" })
end)
check.fails("SentencePiece encode expects a string", function() identity:encode(1) end)
check.fails("SentencePiece tokenize expects a string", function() identity:tokenize(nil) end)
check.fails("SentencePiece normalize expects a string", function() identity:normalize(1) end)
check.fails("unknown SentencePiece decode option", function() identity:decode({ 1 }, { typo = true }) end)
check.fails("SentencePiece decode skip_special_tokens must be a boolean", function()
    identity:decode({ 1 }, { skip_special_tokens = 1 })
end)
check.fails("token id is out of range", function() identity:decode({ 9999 }) end)
check.fails("SentencePiece decode expects an ID array", function() identity:decode("x") end)
check.fails("token is not in vocabulary", function() identity:token_to_id("missing") end)
check.fails("token_to_id expects a string", function() identity:token_to_id(1) end)
check.fails("token id is out of range", function() identity:id_to_token(0) end)
check.fails("invalid SentencePiece tokenizer state", function() T.SentencePiece({ kind = "BPE", format = 1 }) end)
check.fails("unknown SentencePiece tokenizer state field", function()
    local state = identity:state_dict(); state.extra = true; T.SentencePiece(state)
end)
check.fails("SentencePiece pieces, scores, and types lengths differ", function()
    local state = identity:state_dict(); state.types[#state.types] = nil; T.SentencePiece(state)
end)
check.fails("SentencePiece trainer model_type is invalid", function()
    local state = identity:state_dict(); state.trainer.model_type = "other"; T.SentencePiece(state)
end)
check.fails("SentencePiece piece type is invalid", function()
    local state = identity:state_dict(); state.types[1] = "weird"; T.SentencePiece(state)
end)

-- SampleEncode: native SentencePiece deterministic edges and explicit-RNG sampling.
local function plus_one(values)
    local result = {}
    for index = 1, #values do result[index] = values[index] + 1 end
    return result
end
for _, case in ipairs(sampling_fixture.native) do
    local tokenizer = loaded_models[case.model]
    local output = tokenizer:sample_encode(case.text, case.options)
    list_equal(output.ids, plus_one(case.ids), "SentencePiece sample_encode native ids " .. case.name)
    list_equal(output.tokens, case.tokens, "SentencePiece sample_encode native tokens " .. case.name)
    local untouched_source = sm.random.generator(777)
    local ignored = tokenizer:sample_encode(case.text, (function()
        local options = {}
        for key, value in pairs(case.options) do options[key] = value end
        options.source = untouched_source
        return options
    end)())
    list_equal(ignored.ids, output.ids, "SentencePiece deterministic sample ignores source " .. case.name)
    assert(untouched_source:state_dict().block_low == 0,
        "SentencePiece deterministic sample must not advance source " .. case.name)
end
for _, case in ipairs(sampling_fixture.stochastic) do
    local tokenizer = loaded_models[case.model]
    local source = case.source == "generator" and sm.random.generator(case.seed) or sm.random.key(case.seed)
    for call_index, call in ipairs(case.calls) do
        local options = {}
        for key, value in pairs(call.options) do options[key] = value end
        options.source = source
        local output = tokenizer:sample_encode(call.text, options)
        list_equal(output.ids, plus_one(call.ids),
            ("SentencePiece sampling %s call %d ids"):format(case.name, call_index))
        list_equal(output.tokens, call.tokens,
            ("SentencePiece sampling %s call %d tokens"):format(case.name, call_index))
        if call.position ~= nil and case.source == "generator" then
            local state = source:state_dict()
            assert(state.block_low == call.position and state.block_high == 0,
                ("SentencePiece sampling %s call %d generator position"):format(case.name, call_index))
        end
    end
end
-- Deterministic branches ignore source, defaults match native SentencePiece Python values,
-- negative Unigram nbest_size means lattice sampling, and BPE ignores nbest_size.
local sample_bpe = loaded_models.bpe
local sample_identity = loaded_models.identity
local default_sample = sample_bpe:sample_encode("hello world", { source = sm.random.generator(5) })
local explicit_sample = sample_bpe:sample_encode("hello world",
    { nbest_size = -1, alpha = 0.1, source = sm.random.generator(5) })
list_equal(default_sample.ids, explicit_sample.ids, "SentencePiece sample_encode default options")
local ignored_bpe_nbest = sample_bpe:sample_encode("hello world",
    { nbest_size = 1, alpha = 0.4, source = sm.random.generator(5) })
local explicit_bpe_nbest = sample_bpe:sample_encode("hello world",
    { nbest_size = -1, alpha = 0.4, source = sm.random.generator(5) })
list_equal(ignored_bpe_nbest.ids, explicit_bpe_nbest.ids, "SentencePiece BPE ignores nbest_size")
local negative_lattice_a = sample_identity:sample_encode("hello playing lowest",
    { nbest_size = -1, alpha = 0.6, source = sm.random.generator(8) })
local negative_lattice_b = sample_identity:sample_encode("hello playing lowest",
    { nbest_size = -7, alpha = 0.6, source = sm.random.generator(8) })
list_equal(negative_lattice_a.ids, negative_lattice_b.ids, "SentencePiece negative nbest_size uses lattice")
for _, nbest_size in ipairs({ 0, 1 }) do
    local deterministic = sample_identity:sample_encode("hello world", { nbest_size = nbest_size, alpha = 0.5 })
    list_equal(deterministic.ids, sample_identity:encode("hello world"),
        "SentencePiece unigram deterministic sample ids")
    list_equal(deterministic.tokens, sample_identity:tokenize("hello world"),
        "SentencePiece unigram deterministic sample tokens")
end
-- Key sources repeat each call; generator state checkpoint/resume continues the exact stream.
local key_case = sampling_fixture.stochastic[1]
for _, case in ipairs(sampling_fixture.stochastic) do
    if case.source == "key" then key_case = case; break end
end
local key_model = loaded_models[key_case.model]
local key_source = sm.random.key(key_case.seed)
local key_options = {}
for key, value in pairs(key_case.calls[1].options) do key_options[key] = value end
key_options.source = key_source
local key_first = key_model:sample_encode(key_case.calls[1].text, key_options)
local key_second = key_model:sample_encode(key_case.calls[1].text, key_options)
list_equal(key_second.ids, key_first.ids, "SentencePiece random key is stateless and repeatable")
for _, case in ipairs(sampling_fixture.stochastic) do
    if case.name == "bpe_generator_seed_1" then
        local tokenizer = loaded_models[case.model]
        local generator = sm.random.generator(case.seed)
        local function call_with(call, source)
            local options = {}
            for key, value in pairs(call.options) do options[key] = value end
            options.source = source
            return tokenizer:sample_encode(call.text, options)
        end
        call_with(case.calls[1], generator)
        local saved = generator:state_dict()
        local expected = case.calls[2]
        local continued = call_with(expected, generator)
        list_equal(continued.ids, plus_one(expected.ids), "SentencePiece generator continuation ids")
        assert(generator:state_dict().block_low == expected.position,
            "SentencePiece generator continuation position")
        local restored = sm.random.generator(123456)
        restored:load_state_dict(saved)
        local resumed = call_with(expected, restored)
        list_equal(resumed.ids, continued.ids, "SentencePiece generator checkpoint resume ids")
        list_equal(resumed.tokens, continued.tokens, "SentencePiece generator checkpoint resume tokens")
        assert(restored:state_dict().block_low == expected.position,
            "SentencePiece generator checkpoint resume position")
    end
end
-- Sampling validation and atomic failure behavior.
check.fails("SentencePiece sample_encode expects a string", function()
    sample_bpe:sample_encode(1, { source = sm.random.generator(1) })
end)
check.fails("SentencePiece sample_encode options must be a table", function()
    sample_bpe:sample_encode("hello", "bad")
end)
check.fails("unknown SentencePiece sample_encode option: typo", function()
    sample_bpe:sample_encode("hello", { typo = true })
end)
check.fails("SentencePiece sample_encode source must be a random key or generator", function()
    sample_bpe:sample_encode("hello", { source = {} })
end)
check.fails("SentencePiece sample_encode requires a random key or generator in source", function()
    sample_bpe:sample_encode("hello", { alpha = 0.5 })
end)
check.fails("SentencePiece sample_encode requires a random key or generator in source", function()
    sample_identity:sample_encode("hello", { nbest_size = 3, alpha = 0.5 })
end)
check.fails("SentencePiece sample_encode alpha must be non-negative and finite in float32", function()
    sample_bpe:sample_encode("hello", { alpha = -0.1, source = sm.random.generator(1) })
end)
check.fails("SentencePiece sample_encode alpha must be non-negative and finite in float32", function()
    sample_bpe:sample_encode("hello", { alpha = math.huge, source = sm.random.generator(1) })
end)
check.fails("SentencePiece sample_encode alpha must be non-negative and finite in float32", function()
    sample_bpe:sample_encode("hello", { alpha = 0 / 0, source = sm.random.generator(1) })
end)
check.fails("SentencePiece sample_encode alpha must be non-negative and finite in float32", function()
    sample_bpe:sample_encode("hello", { alpha = 1e39, source = sm.random.generator(1) })
end)
check.fails("SentencePiece sample_encode nbest_size must be an exact integer <= 512", function()
    sample_identity:sample_encode("hello", { nbest_size = 513, source = sm.random.generator(1) })
end)
check.fails("SentencePiece sample_encode nbest_size must be an exact integer <= 512", function()
    sample_identity:sample_encode("hello", { nbest_size = 2.5, source = sm.random.generator(1) })
end)
check.fails("SentencePiece sample_encode add_bos must be a boolean", function()
    sample_bpe:sample_encode("hello", { add_bos = 1, source = sm.random.generator(1) })
end)
check.fails("SentencePiece sample_encode max_length must be a positive exact integer", function()
    sample_bpe:sample_encode("hello", { max_length = 0, source = sm.random.generator(1) })
end)
check.fails("SentencePiece sample_encode truncation must be a boolean", function()
    sample_bpe:sample_encode("hello", { max_length = 2, truncation = "yes", source = sm.random.generator(1) })
end)
check.fails("SentencePiece sample_encode max_length is smaller than the added special tokens", function()
    sample_bpe:sample_encode("hello", { add_bos = true, add_eos = true, max_length = 1,
        source = sm.random.generator(1) })
end)
check.fails("SentencePiece bos_token is not in vocabulary", function()
    missing_bos:sample_encode("hello", { add_bos = true })
end)
check.fails("SentencePiece SampleEncode is not available for the current model", function()
    loaded_models.word:sample_encode("hello", { source = sm.random.generator(1) })
end)
check.fails("SentencePiece SampleEncode is not available for the current model", function()
    loaded_models.char:sample_encode("hello", { source = sm.random.generator(1) })
end)
check.fails("unknown SentencePiece encode_batch option: source", function()
    sample_bpe:encode_batch({ "hello" }, { padding = false, source = sm.random.generator(1) })
end)
local atomic_source = sm.random.generator(44)
check.fails("SentencePiece sample_encode max_length is smaller than the added special tokens", function()
    sample_bpe:sample_encode("hello", { alpha = 0.5, add_bos = true, add_eos = true,
        max_length = 1, source = atomic_source })
end)
assert(atomic_source:state_dict().block_low == 0, "SentencePiece sampling validation must not consume RNG")

-- SentencePiece training: native SentencePiece 0.2.3 BPE/WORD/CHAR fixtures.
for _, case in ipairs(training_fixture.cases) do
    local tokenizer = T.train_sentencepiece(case.corpus, case.options)
    local state = tokenizer:state_dict()
    assert(#state.pieces == #case.pieces, "SentencePiece training piece count " .. case.name)
    for index = 1, #case.pieces do
        local expected = case.pieces[index]
        assert(state.pieces[index] == expected.piece,
            ("SentencePiece training piece %s[%d]: %q vs %q"):format(case.name, index,
                state.pieces[index], expected.piece))
        assert(state.types[index] == expected.type,
            ("SentencePiece training type %s[%d]: %s vs %s"):format(case.name, index,
                state.types[index], expected.type))
        assert(math.abs(state.scores[index] - expected.score) <= 1e-5,
            ("SentencePiece training score %s[%d]: %.8f vs %.8f"):format(case.name, index,
                state.scores[index], expected.score))
    end
    for _, probe in ipairs(case.probes) do
        local ids = tokenizer:encode(probe.text)
        list_equal(ids, plus_one(probe.ids), "SentencePiece training ids " .. case.name .. " " .. probe.text)
        list_equal(tokenizer:tokenize(probe.text), probe.tokens,
            "SentencePiece training tokens " .. case.name .. " " .. probe.text)
        assert(tokenizer:decode(ids) == probe.decode,
            "SentencePiece training decode " .. case.name .. " " .. probe.text)
    end
end
-- Iterator corpus, hard/soft vocab limits, wrappers, custom settings, and state restore.
local function fixture_case(name)
    for _, case in ipairs(training_fixture.cases) do
        if case.name == name then return case end
    end
    error("missing training fixture case " .. name)
end
local bpe_default_case = fixture_case("bpe_default")
local iterator_index = 0
local iterator_output = T.train_sentencepiece(function()
    iterator_index = iterator_index + 1
    return bpe_default_case.corpus[iterator_index]
end, bpe_default_case.options)
local array_output = T.train_sentencepiece(bpe_default_case.corpus, bpe_default_case.options)
list_equal(iterator_output:encode("hello world"), array_output:encode("hello world"),
    "SentencePiece training iterator corpus")
local hard_success = T.train_sentencepiece(bpe_default_case.corpus,
    { model_type = "bpe", vocab_size = 35, character_coverage = 1.0,
      hard_vocab_limit = true, pad_id = -1, bos_id = 1, eos_id = 2, unk_id = 0 })
assert(hard_success:vocab_size() == 35, "SentencePiece training hard vocab limit success")
local soft_high = T.train_sentencepiece(bpe_default_case.corpus,
    { model_type = "bpe", vocab_size = 200, character_coverage = 1.0,
      hard_vocab_limit = false, pad_id = -1, bos_id = 1, eos_id = 2, unk_id = 0 })
assert(soft_high:vocab_size() < 200, "SentencePiece training soft vocab limit trims vocabulary")
check.fails("Vocabulary size too high", function()
    T.train_sentencepiece(bpe_default_case.corpus,
        { model_type = "bpe", vocab_size = 200, character_coverage = 1.0,
          hard_vocab_limit = true, pad_id = -1, bos_id = 1, eos_id = 2, unk_id = 0 })
end)
check.fails("Vocabulary size too high", function()
    T.train_sentencepiece(bpe_default_case.corpus,
        { model_type = "word", vocab_size = 100, character_coverage = 1.0,
          hard_vocab_limit = true })
end)
check.fails("Vocabulary size is smaller than required_chars", function()
    T.train_sentencepiece(bpe_default_case.corpus,
        { model_type = "bpe", vocab_size = 10, character_coverage = 1.0,
          hard_vocab_limit = false })
end)
local wrapped_training = T.train_sentencepiece(bpe_default_case.corpus,
    { model_type = "bpe", vocab_size = 35, character_coverage = 1.0,
      hard_vocab_limit = false, add_bos_token = true, add_eos_token = true,
      unk_piece = "<UNK>", bos_piece = "<BOS>", eos_piece = "<EOS>",
      unk_surface = "<?>" })
local wrapped_ids = wrapped_training:encode("hello world")
assert(wrapped_ids[1] == wrapped_training:bos_id() and wrapped_ids[#wrapped_ids] == wrapped_training:eos_id(),
    "SentencePiece training wrappers")
assert(wrapped_training:decode({ wrapped_training:unk_id() }) == "<?>",
    "SentencePiece training custom unk_surface")
assert(wrapped_training:id_to_token(wrapped_training:unk_id()) == "<UNK>"
    and wrapped_training:id_to_token(wrapped_training:bos_id()) == "<BOS>"
    and wrapped_training:id_to_token(wrapped_training:eos_id()) == "<EOS>",
    "SentencePiece training custom special pieces")
local skip_training = T.train_sentencepiece({
    "hello", "", "hello", string.rep("x", 20), "bad\226\150\133line", "world",
}, { model_type = "word", vocab_size = 10, character_coverage = 1.0,
     hard_vocab_limit = false, max_sentence_length = 10, use_all_vocab = true })
assert(skip_training:token_to_id("\226\150\129hello") ~= nil
    and skip_training:token_to_id("\226\150\129world") ~= nil,
    "SentencePiece training skips empty/long/unknown-symbol lines")
assert(skip_training:get_vocab()["\226\150\129" .. string.rep("x", 20)] == nil,
    "SentencePiece training skips long lines")
local roundtrip_source = fixture_case("bpe_byte_fallback")
local roundtrip_training = T.train_sentencepiece(roundtrip_source.corpus, roundtrip_source.options)
local restored_training = T.SentencePiece(roundtrip_training:state_dict())
list_equal(restored_training:encode("😀 snow"), roundtrip_training:encode("😀 snow"),
    "SentencePiece training state reconstruction ids")
assert(restored_training:decode(restored_training:encode("😀 snow")) == "😀 snow",
    "SentencePiece training byte fallback decode")
assert(restored_training:state_dict().trainer.byte_fallback == true
    and restored_training:state_dict().trainer.model_type == "bpe",
    "SentencePiece training state metadata")
local training_checkpoint = os.tmpname()
sm.checkpoint.save(training_checkpoint, { tokenizer = roundtrip_training }, { overwrite = true })
sm.checkpoint.load(training_checkpoint, { tokenizer = restored_training })
os.remove(training_checkpoint)
list_equal(restored_training:encode("你好 hello"), roundtrip_training:encode("你好 hello"),
    "SentencePiece training checkpoint restore")
-- Unigram EM training fixtures from actual SentencePiece 0.2.3 trainer models.
for _, case in ipairs(unigram_training_fixture.cases) do
    local tokenizer = T.train_sentencepiece(case.corpus, case.options)
    local state = tokenizer:state_dict()
    assert(#state.pieces == #case.pieces, "SentencePiece unigram training piece count " .. case.name)
    for index = 1, #case.pieces do
        local expected = case.pieces[index]
        assert(state.pieces[index] == expected.piece,
            ("SentencePiece unigram training piece %s[%d]: %q vs %q"):format(case.name, index,
                state.pieces[index], expected.piece))
        assert(state.types[index] == expected.type,
            ("SentencePiece unigram training type %s[%d]: %s vs %s"):format(case.name, index,
                state.types[index], expected.type))
        assert(math.abs(state.scores[index] - expected.score) <= 1e-5,
            ("SentencePiece unigram training score %s[%d]: %.8f vs %.8f"):format(case.name, index,
                state.scores[index], expected.score))
    end
    for _, probe in ipairs(case.probes) do
        local ids = tokenizer:encode(probe.text)
        list_equal(ids, plus_one(probe.ids), "SentencePiece unigram training ids " .. case.name .. " " .. probe.text)
        list_equal(tokenizer:tokenize(probe.text), probe.tokens,
            "SentencePiece unigram training tokens " .. case.name .. " " .. probe.text)
        assert(tokenizer:decode(ids) == probe.decode,
            "SentencePiece unigram training decode " .. case.name .. " " .. probe.text)
    end
end
-- Unigram is the default model_type; dynamic seed sizing matches explicit large seeds.
local unigram_default_case
for _, case in ipairs(unigram_training_fixture.cases) do
    if case.name == "unigram_default" then unigram_default_case = case; break end
end
local default_unigram_options = {}
for key, value in pairs(unigram_default_case.options) do
    if key ~= "model_type" then default_unigram_options[key] = value end
end
local default_unigram = T.train_sentencepiece(unigram_default_case.corpus, default_unigram_options)
list_equal(default_unigram:encode("hello world"), plus_one(unigram_default_case.probes[1].ids),
    "SentencePiece unigram default model_type")
local zero_seed_options = {}
for key, value in pairs(default_unigram_options) do zero_seed_options[key] = value end
zero_seed_options.seed_sentencepiece_size = 0
local zero_seed = T.train_sentencepiece(unigram_default_case.corpus, zero_seed_options)
list_equal(zero_seed:encode("hello world"), default_unigram:encode("hello world"),
    "SentencePiece unigram dynamic seed size")
local unigram_fallback = T.train_sentencepiece(unigram_default_case.corpus,
    { vocab_size = 300, character_coverage = 1.0, hard_vocab_limit = false,
      byte_fallback = true, unk_id = -1 })
assert(unigram_fallback:unk_id() == nil, "SentencePiece unigram byte fallback permits unk_id=-1")
assert(unigram_fallback:decode(unigram_fallback:encode("😀")) == "😀",
    "SentencePiece unigram byte fallback unknown decode")
local unigram_restored = T.SentencePiece(default_unigram:state_dict())
list_equal(unigram_restored:encode("snowmoon moon"), default_unigram:encode("snowmoon moon"),
    "SentencePiece unigram state reconstruction")
-- Unigram-specific hard vocab limit and EM option validation.
local hard_unigram_options = {}
for key, value in pairs(unigram_default_case.options) do
    if key ~= "model_type" then hard_unigram_options[key] = value end
end
hard_unigram_options.vocab_size = 60
hard_unigram_options.hard_vocab_limit = true
check.fails("Vocabulary size too high", function()
    T.train_sentencepiece(unigram_default_case.corpus, hard_unigram_options)
end)
check.fails("SentencePiece training seed_sentencepiece_size must be an exact integer", function()
    T.train_sentencepiece(unigram_default_case.corpus,
        { model_type = "unigram", vocab_size = 35, seed_sentencepiece_size = -1 })
end)
check.fails("SentencePiece training shrinking_factor must be in [0.5, 0.95]", function()
    T.train_sentencepiece(unigram_default_case.corpus,
        { model_type = "unigram", vocab_size = 35, shrinking_factor = 0.4 })
end)
check.fails("SentencePiece training shrinking_factor must be in [0.5, 0.95]", function()
    T.train_sentencepiece(unigram_default_case.corpus,
        { model_type = "unigram", vocab_size = 35, shrinking_factor = 0.96 })
end)
check.fails("SentencePiece training num_sub_iterations must be an exact integer", function()
    T.train_sentencepiece(unigram_default_case.corpus,
        { model_type = "unigram", vocab_size = 35, num_sub_iterations = 11 })
end)
check.fails("SentencePiece training num_threads must be an exact integer", function()
    T.train_sentencepiece(unigram_default_case.corpus,
        { model_type = "unigram", vocab_size = 35, num_threads = 1025 })
end)
check.fails("SentencePiece training use_all_vocab is only valid for word or char models", function()
    T.train_sentencepiece(unigram_default_case.corpus,
        { model_type = "unigram", vocab_size = 35, use_all_vocab = true })
end)

-- BPE auto_character_coverage global-search pruning fixtures.
for _, case in ipairs(auto_coverage_fixture.cases) do
    local tokenizer = T.train_sentencepiece(case.corpus, case.options)
    local state = tokenizer:state_dict()
    assert(#state.pieces == #case.pieces, "SentencePiece auto coverage piece count " .. case.name)
    assert(state.trainer.byte_fallback == true, "SentencePiece auto coverage byte fallback " .. case.name)
    for index = 1, #case.pieces do
        local expected = case.pieces[index]
        assert(state.pieces[index] == expected.piece,
            ("SentencePiece auto coverage piece %s[%d]: %q vs %q"):format(case.name, index,
                state.pieces[index], expected.piece))
        assert(state.types[index] == expected.type,
            ("SentencePiece auto coverage type %s[%d]: %s vs %s"):format(case.name, index,
                state.types[index], expected.type))
        assert(math.abs(state.scores[index] - expected.score) <= 1e-5,
            ("SentencePiece auto coverage score %s[%d]: %.8f vs %.8f"):format(case.name, index,
                state.scores[index], expected.score))
    end
    for _, probe in ipairs(case.probes) do
        local ids = tokenizer:encode(probe.text)
        list_equal(ids, plus_one(probe.ids), "SentencePiece auto coverage ids " .. case.name .. " " .. probe.text)
        list_equal(tokenizer:tokenize(probe.text), probe.tokens,
            "SentencePiece auto coverage tokens " .. case.name .. " " .. probe.text)
        assert(tokenizer:decode(ids) == probe.decode,
            "SentencePiece auto coverage decode " .. case.name .. " " .. probe.text)
    end
    if case.name == "auto_bpe_default" then
        local restored = T.SentencePiece(state)
        list_equal(restored:encode("😀 snow"), tokenizer:encode("😀 snow"),
            "SentencePiece auto coverage state reconstruction")
    end
end
-- Unigram auto_character_coverage sparse-pruning fixtures (native
-- SentencePiece 0.2.3 --use_sparse_pruning=true --post_l1_debias=true).
for _, case in ipairs(unigram_auto_coverage_fixture.cases) do
    local tokenizer = T.train_sentencepiece(case.corpus, case.options)
    local state = tokenizer:state_dict()
    assert(#state.pieces == #case.pieces, "SentencePiece unigram auto coverage piece count " .. case.name)
    assert(state.trainer.byte_fallback == true, "SentencePiece unigram auto coverage byte fallback " .. case.name)
    for index = 1, #case.pieces do
        local expected = case.pieces[index]
        assert(state.pieces[index] == expected.piece,
            ("SentencePiece unigram auto coverage piece %s[%d]: %q vs %q"):format(case.name, index,
                state.pieces[index], expected.piece))
        assert(state.types[index] == expected.type,
            ("SentencePiece unigram auto coverage type %s[%d]: %s vs %s"):format(case.name, index,
                state.types[index], expected.type))
        assert(math.abs(state.scores[index] - expected.score) <= 1e-5,
            ("SentencePiece unigram auto coverage score %s[%d]: %.8f vs %.8f"):format(case.name, index,
                state.scores[index], expected.score))
    end
    for _, probe in ipairs(case.probes) do
        local ids = tokenizer:encode(probe.text)
        list_equal(ids, plus_one(probe.ids),
            "SentencePiece unigram auto coverage ids " .. case.name .. " " .. probe.text)
        list_equal(tokenizer:tokenize(probe.text), probe.tokens,
            "SentencePiece unigram auto coverage tokens " .. case.name .. " " .. probe.text)
        assert(tokenizer:decode(ids) == probe.decode,
            "SentencePiece unigram auto coverage decode " .. case.name .. " " .. probe.text)
    end
    if case.name == "unigram_auto_single_epoch" then
        local restored = T.SentencePiece(state)
        list_equal(restored:encode("hello snow"), tokenizer:encode("hello snow"),
            "SentencePiece unigram auto coverage state reconstruction")
    end
end
do
    local core_trainer = require("snowmoon.data.sentencepiece.trainer.core")
    local unigram_trainer = require("snowmoon.data.sentencepiece.trainer.unigram")
    local cfg = core_trainer.validate_options({ model_type = "unigram", vocab_size = 300,
        auto_character_coverage = true, byte_fallback = true })
    local context = { cfg = cfg, sentences = {} }
    for index = 1, 6 do context.sentences[index] = { text = "snowmoon", weight = 1 } end
    local full = unigram_trainer._extract_seed_candidates(context, 100)
    assert(#full > 0, "SentencePiece unigram chunk seed extraction produced no candidates")
    local has_piece = false
    for _, entry in ipairs(full) do
        assert(not entry.piece:find("\0", 1, true), "SentencePiece seed candidate must not contain NUL")
        if entry.piece == "snowmoon" then has_piece = true end
    end
    assert(has_piece, "SentencePiece unigram chunk seed extraction missing expected candidate")
    for _, limit in ipairs({ 18, 27 }) do
        local chunked = unigram_trainer._extract_seed_candidates(context, 100, limit)
        assert(#chunked == #full, "SentencePiece unigram chunked seed count mismatch at " .. limit)
        for index = 1, #full do
            assert(chunked[index].piece == full[index].piece
                and chunked[index].score == full[index].score,
                "SentencePiece unigram chunked seed mismatch at " .. limit)
        end
    end
    local single_chunk = unigram_trainer._extract_seed_candidates(context, 100, 9)
    for _, entry in ipairs(single_chunk) do
        assert(entry.piece ~= "snowmoon",
            "SentencePiece unigram per-chunk frequency threshold must drop once-per-chunk piece")
    end
    local cutoff = { cfg = cfg, sentences = { { text = "snow", weight = 3 } } }
    assert(#unigram_trainer._extract_seed_candidates(cutoff, 100, 5) == 0,
        "SentencePiece unigram chunk boundary must drop truncated sentence repetitions")
    assert(#unigram_trainer._extract_seed_candidates(cutoff, 100, 500) > 0,
        "SentencePiece unigram unchunked weighted seed extraction failed")
end

-- Built-in nmt_nfkc/nmt_nfkc_cf normalization fixtures.
for _, case in ipairs(normalizer_names_fixture.cases) do
    local tokenizer = T.train_sentencepiece(case.corpus, case.options)
    local state = tokenizer:state_dict()
    assert(#state.pieces == #case.pieces, "SentencePiece built-in normalizer piece count " .. case.name)
    assert(state.normalizer.name == case.options.normalization_rule_name
        and #state.normalizer.precompiled_charsmap > 0, "SentencePiece built-in normalizer state " .. case.name)
    for index = 1, #case.pieces do
        local expected = case.pieces[index]
        assert(state.pieces[index] == expected.piece,
            ("SentencePiece built-in normalizer piece %s[%d]: %q vs %q"):format(case.name, index,
                state.pieces[index], expected.piece))
        assert(state.types[index] == expected.type,
            ("SentencePiece built-in normalizer type %s[%d]: %s vs %s"):format(case.name, index,
                state.types[index], expected.type))
        assert(math.abs(state.scores[index] - expected.score) <= 1e-5,
            ("SentencePiece built-in normalizer score %s[%d]: %.8f vs %.8f"):format(case.name, index,
                state.scores[index], expected.score))
    end
    for _, probe in ipairs(case.probes) do
        assert(tokenizer:normalize(probe.text) == probe.normalized,
            "SentencePiece built-in normalize " .. case.name .. " " .. probe.text)
        local ids = tokenizer:encode(probe.text)
        list_equal(ids, plus_one(probe.ids), "SentencePiece built-in ids " .. case.name .. " " .. probe.text)
        list_equal(tokenizer:tokenize(probe.text), probe.tokens,
            "SentencePiece built-in tokens " .. case.name .. " " .. probe.text)
        assert(tokenizer:decode(ids) == probe.decode,
            "SentencePiece built-in decode " .. case.name .. " " .. probe.text)
    end
    if case.name == "nmt_nfkc_bpe" then
        local path = os.tmpname()
        os.remove(path)
        tokenizer:save_model(path)
        local loaded = T.load_sentencepiece(path)
        os.remove(path)
        assert(loaded:normalize("ＡＢＣ ﬁle") == tokenizer:normalize("ＡＢＣ ﬁle"),
            "SentencePiece built-in saved model normalize")
        list_equal(loaded:encode("ＡＢＣ ﬁle"), tokenizer:encode("ＡＢＣ ﬁle"),
            "SentencePiece built-in saved model encode")
    end
end
-- Training validation errors.
check.fails("SentencePiece training options must be a table", function()
    T.train_sentencepiece({ "hello" }, "bad")
end)
check.fails("unknown SentencePiece training option: typo", function()
    T.train_sentencepiece({ "hello" }, { model_type = "char", vocab_size = 10, typo = true })
end)

check.fails("SentencePiece training model_type must be", function()
    T.train_sentencepiece({ "hello" }, { model_type = "other", vocab_size = 10 })
end)
check.fails("SentencePiece training vocab_size must be an exact integer", function()
    T.train_sentencepiece({ "hello" }, { model_type = "char" })
end)
check.fails("SentencePiece training character_coverage must be in [0.98, 1]", function()
    T.train_sentencepiece({ "hello" }, { model_type = "char", vocab_size = 10, character_coverage = 0.5 })
end)
check.fails("SentencePiece training only supports normalization_rule_name='identity'", function()
    T.train_sentencepiece({ "hello" },
        { model_type = "char", vocab_size = 10, normalization_rule_name = "unknown_norm" })
end)
check.fails("SentencePiece training requires escape_whitespaces=true", function()
    T.train_sentencepiece({ "hello" },
        { model_type = "char", vocab_size = 10, escape_whitespaces = false })
end)
check.fails("SentencePiece training auto_character_coverage is only supported for BPE or Unigram", function()
    T.train_sentencepiece({ "hello" },
        { model_type = "char", vocab_size = 10, auto_character_coverage = true })
end)
check.fails("Vocabulary size must be larger than the number of meta pieces", function()
    T.train_sentencepiece({ "hello" },
        { model_type = "unigram", vocab_size = 259, auto_character_coverage = true, byte_fallback = true })
end)
check.fails("SentencePiece training auto_character_coverage requires byte_fallback=true", function()
    T.train_sentencepiece({ "hello" },
        { model_type = "unigram", vocab_size = 300, auto_character_coverage = true })
end)
check.fails("SentencePiece training auto_character_coverage requires byte_fallback=true", function()
    T.train_sentencepiece({ "hello" },
        { model_type = "bpe", vocab_size = 300, auto_character_coverage = true })
end)
check.fails("SentencePiece training auto_character_coverage cannot be used together with required_chars", function()
    T.train_sentencepiece({ "hello" }, { model_type = "bpe", vocab_size = 300,
        auto_character_coverage = true, byte_fallback = true, required_chars = "x" })
end)
check.fails("SentencePiece training use_all_vocab is only valid for word or char models", function()
    T.train_sentencepiece({ "hello" },
        { model_type = "bpe", vocab_size = 10, use_all_vocab = true })
end)
check.fails("SentencePiece training max_sentencepiece_length must be an exact integer", function()
    T.train_sentencepiece({ "hello" }, { model_type = "char", vocab_size = 10, max_sentencepiece_length = 0 })
end)
check.fails("SentencePiece training max_sentence_length must be an exact integer", function()
    T.train_sentencepiece({ "hello" }, { model_type = "char", vocab_size = 10, max_sentence_length = 9 })
end)
check.fails("SentencePiece training <unk> must be defined unless byte_fallback is true", function()
    T.train_sentencepiece({ "hello" },
        { model_type = "char", vocab_size = 10, unk_id = -1, byte_fallback = false })
end)
check.fails("SentencePiece training meta piece id must be smaller than vocab_size", function()
    T.train_sentencepiece({ "hello" },
        { model_type = "char", vocab_size = 10, bos_id = 20 })
end)
check.fails("SentencePiece training meta piece id is duplicated", function()
    T.train_sentencepiece({ "hello" },
        { model_type = "char", vocab_size = 10, bos_id = 1, eos_id = 1 })
end)
check.fails("must not be defined with control_symbols and user_defined_symbols", function()
    T.train_sentencepiece({ "hello" },
        { model_type = "char", vocab_size = 10, user_defined_symbols = { "<unk>" } })
end)
check.fails("duplicated symbols are not allowed", function()
    T.train_sentencepiece({ "hello" },
        { model_type = "char", vocab_size = 10, control_symbols = { "<x>", "<x>" } })
end)
check.fails("SentencePiece training control_symbols entries must be non-empty strings", function()
    T.train_sentencepiece({ "hello" },
        { model_type = "char", vocab_size = 10, control_symbols = { "" } })
end)
check.fails("SentencePiece training expects at least one text", function()
    T.train_sentencepiece({}, { model_type = "char", vocab_size = 10 })
end)
check.fails("SentencePiece training texts must be strings", function()
    T.train_sentencepiece({ 1 }, { model_type = "char", vocab_size = 10 })
end)
check.fails("SentencePiece training text must be valid UTF-8", function()
    T.train_sentencepiece({ "\255" }, { model_type = "char", vocab_size = 10 })
end)
check.fails("meta pieces", function()
    T.train_sentencepiece({ "hello" },
        { model_type = "char", vocab_size = 100, byte_fallback = true })
end)

-- ModelProto and vocab serialization: exact protobuf/vocab fixtures and round-trips.
local function fresh_tmp()
    local path = os.tmpname()
    os.remove(path)
    return path
end
for _, case in ipairs(serialization_fixture.serialized_cases) do
    local tokenizer = T.SentencePiece(case.state)
    assert(tokenizer:serialized_model_proto() == case.serialized,
        "SentencePiece serialized_model_proto bytes " .. case.name)
    local path = fresh_tmp()
    tokenizer:save_model(path)
    local file = assert(io.open(path, "rb"))
    local written = file:read("*a")
    file:close()
    os.remove(path)
    assert(written == case.serialized, "SentencePiece save_model bytes " .. case.name)
end
for _, case in ipairs(serialization_fixture.serialized_cases) do
    local tokenizer = T.SentencePiece(case.state)
    local path = fresh_tmp()
    tokenizer:save_model(path)
    local loaded = T.load_sentencepiece(path)
    os.remove(path)
    assert(loaded:serialized_model_proto() == case.serialized,
        "SentencePiece serialized_model_proto reload " .. case.name)
end
for _, case in ipairs(serialization_fixture.vocab_cases) do
    local tokenizer = T.SentencePiece(case.state)
    local path = fresh_tmp()
    tokenizer:save_vocab(path, { include_scores = case.include_scores })
    local file = assert(io.open(path, "rb"))
    local written = file:read("*a")
    file:close()
    os.remove(path)
    assert(written == case.vocab_text, "SentencePiece native vocab text " .. case.name)
    local plain_path = fresh_tmp()
    tokenizer:save_vocab(plain_path, { include_scores = not case.include_scores })
    local plain_file = assert(io.open(plain_path, "rb"))
    local plain = plain_file:read("*a")
    plain_file:close()
    os.remove(plain_path)
    assert(plain ~= written, "SentencePiece vocab include_scores toggles score columns " .. case.name)
end
local serialization_probes = { "hello world", "snowmoon", "unknown xyz", "你好 hello", "😀 snow", "ﬁle ﬂow ＡＢＣ" }
for _, name in ipairs({ "identity", "byte", "nfkc", "suffix", "bpe", "bpe_byte", "word", "char", "denormalizer" }) do
    local tokenizer = loaded_models[name]
    local proto = tokenizer:serialized_model_proto()
    local path = fresh_tmp()
    tokenizer:save_model(path)
    local loaded = T.load_sentencepiece(path)
    os.remove(path)
    assert(loaded:serialized_model_proto() == proto, "SentencePiece model roundtrip proto " .. name)
    for _, probe in ipairs(serialization_probes) do
        local ids = tokenizer:encode(probe)
        list_equal(loaded:encode(probe), ids, "SentencePiece model roundtrip ids " .. name .. " " .. probe)
        list_equal(loaded:tokenize(probe), tokenizer:tokenize(probe),
            "SentencePiece model roundtrip tokens " .. name .. " " .. probe)
        assert(loaded:decode(loaded:encode(probe)) == tokenizer:decode(ids),
            "SentencePiece model roundtrip decode " .. name .. " " .. probe)
    end
end
-- Training model_prefix writes native-compatible .model and .vocab files.
local prefix_base = fresh_tmp() .. "_model_prefix"
local prefix_training = T.train_sentencepiece(unigram_default_case.corpus, {
    model_type = "unigram", vocab_size = 35, character_coverage = 1.0,
    hard_vocab_limit = false, pad_id = -1, bos_id = 1, eos_id = 2, unk_id = 0,
    model_prefix = prefix_base,
})
local prefix_model_path, prefix_vocab_path = prefix_base .. ".model", prefix_base .. ".vocab"
local prefix_loaded = T.load_sentencepiece(prefix_model_path)
assert(prefix_loaded:serialized_model_proto() == prefix_training:serialized_model_proto(),
    "SentencePiece model_prefix .model roundtrip")
for _, probe in ipairs({ "hello world", "snowmoon", "hello snow moon" }) do
    list_equal(prefix_loaded:encode(probe), prefix_training:encode(probe),
        "SentencePiece model_prefix encode " .. probe)
end
local prefix_vocab_file = assert(io.open(prefix_vocab_path, "rb"))
local prefix_vocab_text = prefix_vocab_file:read("*a")
prefix_vocab_file:close()
local line_count = 0
for line in prefix_vocab_text:gmatch("[^\n]+") do
    line_count = line_count + 1
    assert(line:find("\t", 1, true) ~= nil, "SentencePiece model_prefix vocab includes scores")
end
assert(line_count == prefix_training:vocab_size(), "SentencePiece model_prefix vocab line count")
os.remove(prefix_model_path)
os.remove(prefix_vocab_path)
local plain_prefix = T.train_sentencepiece(unigram_default_case.corpus, {
    model_type = "bpe", vocab_size = 35, character_coverage = 1.0,
    hard_vocab_limit = false, model_prefix = prefix_base,
    vocabulary_output_piece_score = false,
})
local plain_vocab_file = assert(io.open(prefix_vocab_path, "rb"))
local plain_vocab_text = plain_vocab_file:read("*a")
plain_vocab_file:close()
local plain_lines = 0
for line in plain_vocab_text:gmatch("[^\n]+") do
    plain_lines = plain_lines + 1
    assert(line:find("\t", 1, true) == nil, "SentencePiece vocab plain mode omits scores")
end
assert(plain_lines == plain_prefix:vocab_size(), "SentencePiece plain vocab line count")
os.remove(prefix_model_path)
os.remove(prefix_vocab_path)
-- Save option validation and overwrite protection.
local save_path = fresh_tmp()
prefix_training:save_model(save_path)
check.fails("already exists", function() prefix_training:save_model(save_path) end)
prefix_training:save_model(save_path, { overwrite = true })
check.fails("SentencePiece save_model does not accept include_scores", function()
    prefix_training:save_model(save_path, { overwrite = true, include_scores = true })
end)
check.fails("unknown SentencePiece save option: typo", function()
    prefix_training:save_vocab(save_path, { overwrite = true, typo = true })
end)
check.fails("SentencePiece vocab include_scores must be a boolean", function()
    prefix_training:save_vocab(save_path, { overwrite = true, include_scores = 1 })
end)
check.fails("SentencePiece save options must be a table", function()
    prefix_training:save_model(save_path, "bad")
end)
os.remove(save_path)
check.fails("SentencePiece training model_prefix must be a non-empty string", function()
    T.train_sentencepiece(unigram_default_case.corpus, {
        model_type = "char", vocab_size = 10, model_prefix = "",
    })
end)
check.fails("SentencePiece training model_prefix must be a non-empty string", function()
    T.train_sentencepiece(unigram_default_case.corpus, {
        model_type = "char", vocab_size = 10, model_prefix = 1,
    })
end)
check.fails("SentencePiece training vocabulary_output_piece_score must be a boolean", function()
    T.train_sentencepiece(unigram_default_case.corpus, {
        model_type = "char", vocab_size = 10, vocabulary_output_piece_score = 1,
    })
end)

-- Custom SentencePiece normalization TSV compilation and training fixtures.
local custom_norm_path = fresh_tmp()
do
    local file = assert(io.open(custom_norm_path, "wb"))
    assert(file:write(custom_normalizer_fixture.tsv))
    file:close()
end
for _, case in ipairs(custom_normalizer_fixture.cases) do
    local options = {}
    for key, value in pairs(case.options) do options[key] = value end
    options.normalization_rule_tsv = custom_norm_path
    local tokenizer = T.train_sentencepiece(case.corpus, options)
    local state = tokenizer:state_dict()
    assert(#state.pieces == #case.pieces, "SentencePiece custom normalization piece count " .. case.name)
    assert(state.normalizer.name == "user_defined" and #state.normalizer.precompiled_charsmap > 0,
        "SentencePiece custom normalization state " .. case.name)
    assert(state.normalizer.normalization_rule_tsv == custom_norm_path,
        "SentencePiece custom normalization TSV path " .. case.name)
    for index = 1, #case.pieces do
        local expected = case.pieces[index]
        assert(state.pieces[index] == expected.piece,
            ("SentencePiece custom normalization piece %s[%d]: %q vs %q"):format(case.name, index,
                state.pieces[index], expected.piece))
        assert(state.types[index] == expected.type,
            ("SentencePiece custom normalization type %s[%d]: %s vs %s"):format(case.name, index,
                state.types[index], expected.type))
        assert(math.abs(state.scores[index] - expected.score) <= 1e-5,
            ("SentencePiece custom normalization score %s[%d]: %.8f vs %.8f"):format(case.name, index,
                state.scores[index], expected.score))
    end
    for _, probe in ipairs(case.probes) do
        assert(tokenizer:normalize(probe.text) == probe.normalized,
            "SentencePiece custom normalization normalize " .. case.name .. " " .. probe.text)
        local ids = tokenizer:encode(probe.text)
        list_equal(ids, plus_one(probe.ids),
            "SentencePiece custom normalization ids " .. case.name .. " " .. probe.text)
        list_equal(tokenizer:tokenize(probe.text), probe.tokens,
            "SentencePiece custom normalization tokens " .. case.name .. " " .. probe.text)
        assert(tokenizer:decode(ids) == probe.decode,
            "SentencePiece custom normalization decode " .. case.name .. " " .. probe.text)
    end
    if case.name == "custom_unigram" then
        local path = fresh_tmp()
        tokenizer:save_model(path)
        local loaded = T.load_sentencepiece(path)
        os.remove(path)
        assert(loaded:normalize("abc loop 1") == tokenizer:normalize("abc loop 1"),
            "SentencePiece custom normalization saved model normalize")
        list_equal(loaded:encode("abc loop 1"), tokenizer:encode("abc loop 1"),
            "SentencePiece custom normalization saved model ids")
        local rebuilt = T.SentencePiece(tokenizer:state_dict())
        assert(rebuilt:normalize("abc loop 1") == tokenizer:normalize("abc loop 1"),
            "SentencePiece custom normalization state normalize")
    end
end
-- Explicit name combinations and TSV parser/compiler errors.
local explicit_user_norm = T.train_sentencepiece(custom_normalizer_fixture.cases[1].corpus, {
    model_type = "char", vocab_size = 15, character_coverage = 1.0,
    hard_vocab_limit = false, normalization_rule_name = "user_defined",
    normalization_rule_tsv = custom_norm_path,
})
assert(explicit_user_norm:normalize("abc") == explicit_user_norm:normalize("abc"),
    "SentencePiece custom normalization explicit user_defined")
check.fails("SentencePiece training only supports normalization_rule_name='identity'", function()
    T.train_sentencepiece({ "hello" }, {
        model_type = "char", vocab_size = 10, normalization_rule_name = "nmt_nfkc",
        normalization_rule_tsv = custom_norm_path,
    })
end)
check.fails("SentencePiece training only supports normalization_rule_name='identity', 'nmt_nfkc'", function()
    T.train_sentencepiece({ "hello" }, {
        model_type = "char", vocab_size = 10, normalization_rule_name = "unknown_norm",
    })
end)
check.fails("SentencePiece training only supports normalization_rule_name='identity'", function()
    T.train_sentencepiece({ "hello" }, {
        model_type = "char", vocab_size = 10, normalization_rule_name = "user_defined",
    })
end)
local missing_norm_path = fresh_tmp()
check.fails("could not read SentencePiece normalization TSV", function()
    T.train_sentencepiece({ "hello" }, {
        model_type = "char", vocab_size = 10, normalization_rule_tsv = missing_norm_path,
    })
end)
local function norm_case(text)
    local path = fresh_tmp()
    local file = assert(io.open(path, "wb"))
    assert(file:write(text))
    file:close()
    return path
end
local empty_norm = norm_case("")
check.fails("SentencePiece normalization TSV contains no rules", function()
    T.train_sentencepiece({ "hello" }, { model_type = "char", vocab_size = 10, normalization_rule_tsv = empty_norm })
end)
os.remove(empty_norm)
local bad_cases = {
    { "0061\t0061\n", "SentencePiece normalization TSV line 1 has identity conversion" },
    { "\t0041\n", "SentencePiece normalization TSV line 1 has empty source" },
    { "ZZ\t0041\n", "SentencePiece normalization TSV line 1 has invalid source codepoint" },
    { "0061\t00ZZ\n", "SentencePiece normalization TSV line 1 has invalid target codepoint" },
    { "D800\t0041\n", "SentencePiece normalization TSV line 1 has invalid source codepoint" },
    { "0000\t0041\n", "SentencePiece normalization TSV line 1 must not contain U+0000" },
    { "110000\t0041\n", "SentencePiece normalization TSV line 1 has invalid source codepoint" },
}
for _, case in ipairs(bad_cases) do
    local path = norm_case(case[1])
    check.fails(case[2], function()
        T.train_sentencepiece({ "hello" }, { model_type = "char", vocab_size = 10, normalization_rule_tsv = path })
    end)
    os.remove(path)
end
-- Duplicate sources last-wins, deletion, CRLF, and U+ prefix parsing.
local duplicate_path = norm_case("U+0061\t0062\r\n0061\t0063\n0064\t\n")
local duplicate_blob = charsmap.compile_tsv(duplicate_path)
os.remove(duplicate_path)
local duplicate_spec = {
    name = "user_defined", precompiled_charsmap = duplicate_blob, normalization_rule_tsv = "",
    add_dummy_prefix = false, remove_extra_whitespaces = false, escape_whitespaces = false,
}
local duplicate_normalizer = sp_format.build_normalizer(duplicate_spec,
    { treat_whitespace_as_suffix = false }, {})
assert(sp_format.normalize_text(duplicate_normalizer, "ad") == "c",
    "SentencePiece normalization TSV duplicate source last-wins and deletion")
os.remove(custom_norm_path)

-- Trainer input formats: TSV frequencies, seed_sentencepieces_file, delimiter.
for _, case in ipairs(trainer_inputs_fixture.cases) do
    local options = {}
    for key, value in pairs(case.options) do options[key] = value end
    local seed_path
    if case.seed_file ~= nil then
        seed_path = fresh_tmp()
        local file = assert(io.open(seed_path, "wb"))
        assert(file:write(case.seed_file))
        file:close()
        options.seed_sentencepieces_file = seed_path
    end
    local tokenizer = T.train_sentencepiece(case.inputs, options)
    if seed_path ~= nil then os.remove(seed_path) end
    local state = tokenizer:state_dict()
    assert(#state.pieces == #case.pieces, "SentencePiece trainer input piece count " .. case.name)
    for index = 1, #case.pieces do
        local expected = case.pieces[index]
        assert(state.pieces[index] == expected.piece,
            ("SentencePiece trainer input piece %s[%d]: %q vs %q"):format(case.name, index,
                state.pieces[index], expected.piece))
        assert(state.types[index] == expected.type,
            ("SentencePiece trainer input type %s[%d]: %s vs %s"):format(case.name, index,
                state.types[index], expected.type))
        assert(math.abs(state.scores[index] - expected.score) <= 1e-5,
            ("SentencePiece trainer input score %s[%d]: %.8f vs %.8f"):format(case.name, index,
                state.scores[index], expected.score))
    end
    for _, probe in ipairs(case.probes) do
        local ids = tokenizer:encode(probe.text)
        list_equal(ids, plus_one(probe.ids), "SentencePiece trainer input ids " .. case.name .. " " .. probe.text)
        list_equal(tokenizer:tokenize(probe.text), probe.tokens,
            "SentencePiece trainer input tokens " .. case.name .. " " .. probe.text)
        assert(tokenizer:decode(ids) == probe.decode,
            "SentencePiece trainer input decode " .. case.name .. " " .. probe.text)
    end
end
-- TSV iterator input and empty-word skip match SentencePiece text/TSV semantics.
local tsv_iter_lines = { "hello\t2", "\t3", "world\t1" }
local tsv_iter_index = 0
local tsv_iter_trainer = T.train_sentencepiece(function()
    tsv_iter_index = tsv_iter_index + 1
    return tsv_iter_lines[tsv_iter_index]
end, { model_type = "char", vocab_size = 12, character_coverage = 1.0,
    hard_vocab_limit = false, input_format = "tsv" })
assert(#tsv_iter_trainer:encode("hello") > 0 and #tsv_iter_trainer:encode("world") > 0,
    "SentencePiece TSV iterator and empty-word filtering")
check.fails("SentencePiece training input_format='tsv' line 1 must be word<TAB>freq", function()
    T.train_sentencepiece({ "" }, { model_type = "char", vocab_size = 10, input_format = "tsv" })
end)
-- Input-option validation errors.
check.fails("SentencePiece training input_format must be 'text' or 'tsv'", function()
    T.train_sentencepiece({ "hello" }, { model_type = "char", vocab_size = 10, input_format = "csv" })
end)
check.fails("SentencePiece training input_format='tsv' line 1 must be word<TAB>freq", function()
    T.train_sentencepiece({ "hello" }, { model_type = "char", vocab_size = 10, input_format = "tsv" })
end)
check.fails("SentencePiece training input_format='tsv' line 1 must be word<TAB>freq", function()
    T.train_sentencepiece({ "a\tb\tc" }, { model_type = "char", vocab_size = 10, input_format = "tsv" })
end)
check.fails("SentencePiece training input_format='tsv' line 1 could not parse frequency", function()
    T.train_sentencepiece({ "hello\tx" }, { model_type = "char", vocab_size = 10, input_format = "tsv" })
end)
check.fails("SentencePiece training input_format='tsv' line 1 frequency must be a positive integer", function()
    T.train_sentencepiece({ "hello\t0" }, { model_type = "char", vocab_size = 10, input_format = "tsv" })
end)
local missing_seed_path = fresh_tmp()
check.fails("could not read SentencePiece seed_sentencepieces_file", function()
    T.train_sentencepiece({ "hello world" }, {
        model_type = "unigram", vocab_size = 35, character_coverage = 1.0,
        hard_vocab_limit = false, seed_sentencepieces_file = missing_seed_path,
    })
end)
local bad_seed_path = fresh_tmp()
do
    local file = assert(io.open(bad_seed_path, "wb"))
    assert(file:write("hello\n"))
    file:close()
end
check.fails("SentencePiece seed_sentencepieces_file line 1 must be piece<TAB>freq", function()
    T.train_sentencepiece({ "hello world" }, {
        model_type = "unigram", vocab_size = 35, character_coverage = 1.0,
        hard_vocab_limit = false, seed_sentencepieces_file = bad_seed_path,
    })
end)
os.remove(bad_seed_path)
local zero_seed_path = fresh_tmp()
do
    local file = assert(io.open(zero_seed_path, "wb"))
    assert(file:write("hello\t0\n"))
    file:close()
end
check.fails("SentencePiece seed_sentencepieces_file line 1 could not parse frequency", function()
    T.train_sentencepiece({ "hello world" }, {
        model_type = "unigram", vocab_size = 35, character_coverage = 1.0,
        hard_vocab_limit = false, seed_sentencepieces_file = zero_seed_path,
    })
end)
os.remove(zero_seed_path)
check.fails("SentencePiece training seed_sentencepieces_file is only supported for UNIGRAM model", function()
    T.train_sentencepiece({ "hello world" }, {
        model_type = "bpe", vocab_size = 35, character_coverage = 1.0,
        hard_vocab_limit = false, seed_sentencepieces_file = "seed.tsv",
    })
end)
check.fails("SentencePiece training pretokenization_delimiter is only supported for UNIGRAM or BPE models", function()
    T.train_sentencepiece({ "hello world" }, {
        model_type = "char", vocab_size = 15, character_coverage = 1.0,
        hard_vocab_limit = false, pretokenization_delimiter = "::",
    })
end)
check.fails("SentencePiece training pretokenization_delimiter must be valid UTF-8", function()
    T.train_sentencepiece({ "hello world" }, {
        model_type = "unigram", vocab_size = 35, character_coverage = 1.0,
        hard_vocab_limit = false, pretokenization_delimiter = "\255",
    })
end)

print("PASS " .. device .. " SentencePiece/Unigram/BPE/WORD/CHAR/denormalizer models, normalization, encoding, offsets, nbest, sampling, BPE/WORD/CHAR/Unigram training, auto coverage, sparse pruning, chunked seed extraction, built-in normalizers, serialization, custom normalization, trainer inputs, unk_piece/reverse, structured batching, byte fallback, state, checkpoint, and validation")
