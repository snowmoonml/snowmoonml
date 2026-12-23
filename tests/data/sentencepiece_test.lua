-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local T = sm.tokenizer
local fixture = require("tests.fixtures.sentencepiece")
local other_fixture = require("tests.fixtures.sentencepiece_models")
local batch_fixture = require("tests.fixtures.sentencepiece_batch")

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
        assert(tokenizer:decode({ tokenizer:unk_id() }) == model.unk_surface, "SentencePiece unk surface " .. model.name)
        assert(tokenizer:decode({ tokenizer:bos_id(), tokenizer:eos_id() }) == model.control_decode,
            "SentencePiece control decode " .. model.name)
    end
end
check_models(fixture.models)
check_models(other_fixture.models)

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
check.fails("SentencePiece denormalizer charsmap is not supported", function() T.load_sentencepiece(tmp) end)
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

print("PASS " .. device .. " SentencePiece/Unigram/BPE/WORD/CHAR model loading, normalization, encoding, unk_piece/reverse, structured batching, byte fallback, state, checkpoint, and validation")
