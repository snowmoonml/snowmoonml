-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local T = sm.tokenizer

local function list_equal(actual, expected, label)
    assert(#actual == #expected, label .. " length: expected " .. #expected .. ", got " .. #actual)
    for index = 1, #expected do
        assert(actual[index] == expected[index],
            ("%s[%d]: expected %s, got %s"):format(label, index, tostring(expected[index]), tostring(actual[index])))
    end
end

-- Byte-level BPE base alphabet
local base = T.train_bpe({ "Hello" }, { vocab_size = 256, min_frequency = 1 })
assert(base:vocab_size() == 256)
list_equal(base:convert_ids_to_tokens({ 1, 33, 34, 256 }), { "Ā", "Ġ", "!", "ÿ" }, "byte vocabulary mapping")
local sample = "Hello world! café 🌍\n\tmultiple  spaces"
local ids = base:encode(sample)
assert(#ids == #sample, "no-merge byte BPE should emit one token per byte")
assert(base:decode(ids) == sample, "byte BPE round trip failed")
assert(base:decode({ 256 }) == "\239\191\189", "invalid decoded bytes should become U+FFFD")
assert(base:decode({ 33 }) == " " and base:decode(base:encode("hello")) == "hello")

-- Explicit merges, cache reuse, chunk boundaries, specials, truncation
local vocab = base:state_dict().tokens
for _, token in ipairs({ "Ġw", "Ġwo", "o!", "Ġwor" }) do vocab[#vocab + 1] = token end
local bpe = T.BPE({
    vocab = vocab,
    merges = { "Ġ w", { "Ġw", "o" }, { "Ġwo", "r" }, { "o", "!" } },
    special_tokens = { "<|endoftext|>" },
    add_bos_token = true,
    add_eos_token = true,
})
list_equal(bpe:tokenize(" wow"), { "Ġwo", "w" }, "BPE merges")
assert(bpe:decode(bpe:encode(" wow"), { skip_special_tokens = true }) == " wow")
list_equal(bpe:tokenize("o!"), { "o", "!" }, "merge boundary")
local special_id = bpe:token_to_id("<|endoftext|>")
list_equal(bpe:encode("<|endoftext|>"), { special_id, special_id, special_id }, "inline/bos/eos specials")
local special_text = "low<|endoftext|>low"
local special_ids = bpe:encode(special_text)
assert(bpe:decode(special_ids) == "<|endoftext|>low<|endoftext|>low<|endoftext|>")
assert(bpe:decode(special_ids, { skip_special_tokens = true }) == "lowlow")
local truncated = bpe:encode(" wow", { max_length = 3 })
assert(#truncated == 3 and truncated[1] == special_id and truncated[3] == special_id)
check.fails("smaller than the added special tokens", function() bpe:encode("low", { max_length = 1 }) end)
check.fails("unknown BPE encode option", function() bpe:encode("low", { padding = true }) end)
check.fails("duplicate pair", function()
    T.BPE({ vocab = vocab, merges = { "Ġ w", { "Ġ", "w" } } })
end)
check.fails("token missing from vocab", function() T.BPE({ vocab = { "a" }, merges = { "a b" } }) end)

-- BPE training, determinism, non-byte mode, state, checkpoints
local corpus = { "low lower lowest", "newer wider", "low lower" }
local settings = { vocab_size = 266, min_frequency = 2, lowercase = true, special_tokens = { "<|endoftext|>" } }
local trained = T.train_bpe(corpus, settings)
assert(trained:vocab_size() <= 266 and trained:token_to_id("<|endoftext|>") == 1)
local again = T.train_bpe(corpus, settings)
assert(trained:state_dict().tokens[100] == again:state_dict().tokens[100])
assert(#trained:state_dict().merges == #again:state_dict().merges)
local text = "Low lower LOWEST wider unknown"
local encoded = trained:encode(text)
assert(trained:decode(encoded) == text:lower(), "trained BPE round trip failed")
assert(#encoded < #text:lower(), "BPE merges should reduce token count")
local iterator = function()
    local index = 0
    return function()
        index = index + 1
        return corpus[index]
    end
end
local from_iterator = T.train_bpe(iterator(), { vocab_size = 266, min_frequency = 2, lowercase = true })
assert(from_iterator:decode(from_iterator:encode("low lower")) == "low lower")
local no_merges = T.train_bpe({ "abc" }, { vocab_size = 300, min_frequency = 100 })
assert(no_merges:vocab_size() == 256, "high min_frequency should leave only base symbols")
local char_bpe = T.train_bpe({ "banana bandana" }, {
    vocab_size = 20, min_frequency = 2, byte_level = false, lowercase = true,
})
assert(char_bpe:vocab_size() <= 20 and char_bpe:decode(char_bpe:encode("banana bandana")) == "banana bandana")
local prefixed = T.train_bpe({ "hello hello" }, {
    vocab_size = 260, min_frequency = 1, add_prefix_space = true,
})
assert(prefixed:decode(prefixed:encode("hello")) == " hello")
local lower_latin = T.train_bpe({ "Café" }, { vocab_size = 256, lowercase = true })
assert(lower_latin:decode(lower_latin:encode("Café")) == "café")

local saved_bpe = trained:state_dict()
local loaded_bpe = T.BPE(saved_bpe)
assert(loaded_bpe:decode(loaded_bpe:encode(text)) == trained:decode(trained:encode(text)))
assert(loaded_bpe:vocab_size() == trained:vocab_size())
list_equal(trained:decode_batch(trained:encode_batch({ "low", "lower" })), { "low", "lower" }, "BPE batch")
local path = os.tmpname()
sm.checkpoint.save(path, { tokenizer = trained }, { overwrite = true })
local restored_bpe = T.train_bpe({ "different" }, { vocab_size = 256, lowercase = false })
assert(restored_bpe:vocab_size() ~= trained:vocab_size())
sm.checkpoint.load(path, { tokenizer = restored_bpe })
os.remove(path)
assert(restored_bpe:vocab_size() == trained:vocab_size())
assert(restored_bpe:decode(restored_bpe:encode(text)) == trained:decode(trained:encode(text)))
check.fails("invalid BPE tokenizer state", function() trained:load_state_dict({ kind = "BPE", format = 999 }) end)

-- Unknown token fallback
local tiny = T.BPE({
    vocab = { "a", "b", "ab", "<unk>" }, merges = { "a b" }, byte_level = false,
    unk_token = "<unk>", bos_token = false, eos_token = false,
})
list_equal(tiny:encode("abx"), { 3, 4 }, "unknown fallback")
assert(tiny:decode(tiny:encode("abx")) == "ab<unk>")
tiny._unk_id = nil
check.fails("unk_token is missing", function() tiny:encode("x") end)

-- WordPiece training, deterministic ordering, exclusions, and fixtures
local wp_training_fixtures = require("tests.fixtures.wordpiece_training")
local wp_training_corpora = {
    basic = { "low lower lowest newer wider low lower", "hello world", "Hello World hello", "unaffable playing" },
    min_frequency_one = { "abab ab ac" },
    unicode = { "Café, naïve! café...", "你好 world", "don't stop—playing." },
    initial_alphabet = { "low lower lowest newer wider low lower", "hello world" },
    limit_alphabet = { "aaaaa bbbb ccc dd e" },
}
for _, case in ipairs(wp_training_fixtures.cases) do
    local corpus_case = wp_training_corpora[case.name]
    assert(corpus_case ~= nil, "missing WordPiece training fixture corpus: " .. case.name)
    local trained_wp = T.train_wordpiece(corpus_case, case.options)
    local trained_wp_tokens = trained_wp:state_dict().tokens
    assert(#trained_wp_tokens == case.vocab_size,
        ("WordPiece training %s vocab size: expected %d, got %d"):format(case.name, case.vocab_size, #trained_wp_tokens))
    local sorted_wp_tokens = {}
    for index, token in ipairs(trained_wp_tokens) do sorted_wp_tokens[index] = token end
    table.sort(sorted_wp_tokens)
    list_equal(sorted_wp_tokens, case.vocab, "WordPiece training vocab " .. case.name)
    local repeated_wp = T.train_wordpiece(corpus_case, case.options)
    list_equal(repeated_wp:state_dict().tokens, trained_wp_tokens, "deterministic WordPiece training " .. case.name)
    for _, sample_case in ipairs(case.samples) do
        local sample_tokens = trained_wp:tokenize(sample_case.text)
        list_equal(sample_tokens, sample_case.tokens, "WordPiece training tokens " .. case.name .. ": " .. sample_case.text)
        local sample_ids = trained_wp:encode(sample_case.text, { add_special_tokens = false })
        list_equal(trained_wp:convert_ids_to_tokens(sample_ids), sample_case.tokens,
            "WordPiece training encoded tokens " .. case.name .. ": " .. sample_case.text)
    end
end

local order_wp = T.train_wordpiece({ "aaaa bbb c" }, {
    vocab_size = 20, min_frequency = 1,
    special_tokens = { "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]" },
})
local order_wp_tokens = order_wp:state_dict().tokens
assert(#order_wp_tokens == 15, "WordPiece exhaustive merge vocabulary size")
list_equal({ order_wp_tokens[1], order_wp_tokens[2], order_wp_tokens[3], order_wp_tokens[4], order_wp_tokens[5],
    order_wp_tokens[6], order_wp_tokens[7], order_wp_tokens[8], order_wp_tokens[9], order_wp_tokens[10] },
    { "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "b", "c", "##a", "##b" },
    "WordPiece deterministic special/alphabet/continuation order")

local default_wp = T.train_wordpiece({ "low low lower" }, { vocab_size = 20, min_frequency = 1 })
local default_wp_tokens = default_wp:state_dict().tokens
list_equal({ default_wp_tokens[1], default_wp_tokens[2], default_wp_tokens[3], default_wp_tokens[4],
    default_wp_tokens[5] }, { "[UNK]", "[SEP]", "[PAD]", "[CLS]", "[MASK]" },
    "WordPiece training default named special token order")
assert(default_wp:decode(default_wp:encode("low"), { skip_special_tokens = true }) == "low")
assert(default_wp:decode(default_wp:encode("unknown")) == "[CLS] [UNK] [SEP]")
assert(default_wp:decode(default_wp:encode("unknown"), { skip_special_tokens = true }) == "")

local explicit_special_wp = T.train_wordpiece({ "low" }, {
    vocab_size = 15, min_frequency = 1, special_tokens = { "[X]" },
})
local explicit_tokens = explicit_special_wp:state_dict().tokens
list_equal({ explicit_tokens[1], explicit_tokens[2], explicit_tokens[3], explicit_tokens[4], explicit_tokens[5],
    explicit_tokens[6] }, { "[X]", "[UNK]", "[SEP]", "[PAD]", "[CLS]", "[MASK]" },
    "WordPiece training explicit special tokens reserve enabled named tokens")

local custom_named_wp = T.train_wordpiece({ "low" }, {
    vocab_size = 15, min_frequency = 1, special_tokens = {},
    unk_token = "<unk>", sep_token = "</s>", pad_token = "<pad>", cls_token = "<s>", mask_token = "<mask>",
})
local custom_named_tokens = custom_named_wp:state_dict().tokens
list_equal({ custom_named_tokens[1], custom_named_tokens[2], custom_named_tokens[3], custom_named_tokens[4],
    custom_named_tokens[5] }, { "<unk>", "</s>", "<pad>", "<s>", "<mask>" },
    "WordPiece training custom named special tokens")
assert(custom_named_wp:decode(custom_named_wp:encode("low")) == "<s> low </s>")
assert(custom_named_wp:decode(custom_named_wp:encode("unknown")) == "<s> <unk> </s>")

local bare_wp = T.train_wordpiece({ "low low" }, {
    vocab_size = 10, min_frequency = 1, special_tokens = {}, unk_token = false, sep_token = false,
    pad_token = false, cls_token = false, mask_token = false,
})
local bare_tokens = bare_wp:state_dict().tokens
list_equal({ bare_tokens[1], bare_tokens[2], bare_tokens[3] }, { "l", "o", "w" },
    "WordPiece training with special tokens disabled")
assert(bare_wp:decode(bare_wp:encode("low", { add_special_tokens = false })) == "low")

local excluded_wp = T.train_wordpiece({ "[MASK] low" }, {
    vocab_size = 20, min_frequency = 1,
    special_tokens = { "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]" },
})
local excluded_set = {}
for _, token in ipairs(excluded_wp:state_dict().tokens) do excluded_set[token] = true end
assert(excluded_set["[MASK]"] and not excluded_set["["] and not excluded_set["]"])
assert(not excluded_set["m"] and not excluded_set["a"] and not excluded_set["s"] and not excluded_set["k"],
    "reserved special token text must not train alphabet pieces")
assert(excluded_wp:tokenize("[MASK] low")[1] == "[MASK]")

local never_wp = T.train_wordpiece({ "<zzz> hello", "hello<zzz>world" }, {
    vocab_size = 30, min_frequency = 1, special_tokens = {}, unk_token = false, sep_token = false,
    pad_token = false, cls_token = false, mask_token = false, never_split = { "<zzz>" },
})
local never_tokens = never_wp:state_dict().tokens
local never_set = {}
for _, token in ipairs(never_tokens) do never_set[token] = true end
assert(never_tokens[1] == "<zzz>", "never_split reserved token must be first")
assert(not never_set["z"] and not never_set["<"] and not never_set[">"],
    "never_split reserved text must not train alphabet pieces")
local never_encoded_tokens = never_wp:tokenize("hello<zzz>world")
local never_found = false
for _, token in ipairs(never_encoded_tokens) do if token == "<zzz>" then never_found = true end end
assert(never_found, "never_split token should be preserved during training tokenization")

local max_chars_wp = T.train_wordpiece({ "ok zzzzzz" }, {
    vocab_size = 20, min_frequency = 1, special_tokens = {}, unk_token = "[UNK]", sep_token = false,
    pad_token = false, cls_token = false, mask_token = false, max_input_chars_per_word = 3,
})
local max_chars_set = {}
for _, token in ipairs(max_chars_wp:state_dict().tokens) do max_chars_set[token] = true end
assert(not max_chars_set["z"], "words over max_input_chars_per_word must be excluded from training")
list_equal(max_chars_wp:tokenize("zzzzzz"), { "[UNK]" }, "long WordPiece word fallback")
assert(max_chars_wp:decode(max_chars_wp:encode("ok", { add_special_tokens = false })) == "ok")

local limited_initial_wp = T.train_wordpiece({ "aaaa bbbb" }, {
    vocab_size = 10, min_frequency = 1, special_tokens = {}, unk_token = false, sep_token = false,
    pad_token = false, cls_token = false, mask_token = false, initial_alphabet = { "z", "q" }, limit_alphabet = 2,
})
list_equal(limited_initial_wp:state_dict().tokens, { "q", "z" }, "limited alphabet keeps initial characters")

local limit_tie_wp = T.train_wordpiece({ "a b" }, {
    vocab_size = 1, min_frequency = 1, special_tokens = {}, unk_token = false, sep_token = false,
    pad_token = false, cls_token = false, mask_token = false, limit_alphabet = 1,
})
list_equal(limit_tie_wp:state_dict().tokens, { "a" }, "limited alphabet deterministic frequency/codepoint tie break")

local cased_wp_train = T.train_wordpiece({ "Café Café" }, {
    vocab_size = 20, min_frequency = 1, do_lower_case = false, strip_accents = false,
    special_tokens = {}, unk_token = false, sep_token = false, pad_token = false, cls_token = false,
    mask_token = false,
})
assert(cased_wp_train:decode(cased_wp_train:encode("Café", { add_special_tokens = false })) == "Café")
local lower_no_strip_wp_train = T.train_wordpiece({ "Café Café" }, {
    vocab_size = 20, min_frequency = 1, do_lower_case = true, strip_accents = false,
    special_tokens = {}, unk_token = false, sep_token = false, pad_token = false, cls_token = false,
    mask_token = false,
})
assert(lower_no_strip_wp_train:decode(lower_no_strip_wp_train:encode("Café", { add_special_tokens = false })) == "café")
local cased_strip_wp_train = T.train_wordpiece({ "Café Café" }, {
    vocab_size = 20, min_frequency = 1, do_lower_case = false, strip_accents = true,
    special_tokens = {}, unk_token = false, sep_token = false, pad_token = false, cls_token = false,
    mask_token = false,
})
assert(cased_strip_wp_train:decode(cased_strip_wp_train:encode("Café", { add_special_tokens = false })) == "Cafe")

local cjk_split_wp = T.train_wordpiece({ "你好 你好" }, {
    vocab_size = 20, min_frequency = 1, tokenize_chinese_chars = true, special_tokens = {},
    unk_token = false, sep_token = false, pad_token = false, cls_token = false, mask_token = false,
})
list_equal(cjk_split_wp:tokenize("你好"), { "你", "好" }, "WordPiece training CJK character splitting")
local cjk_joined_wp = T.train_wordpiece({ "你好 你好" }, {
    vocab_size = 20, min_frequency = 1, tokenize_chinese_chars = false, special_tokens = {},
    unk_token = false, sep_token = false, pad_token = false, cls_token = false, mask_token = false,
})
list_equal(cjk_joined_wp:tokenize("你好"), { "你好" }, "WordPiece training joined CJK word")

local wp_from_iterator = T.train_wordpiece(iterator(), { vocab_size = 30, min_frequency = 2 })
assert(wp_from_iterator:decode(wp_from_iterator:encode("low lower"), { skip_special_tokens = true }) == "low lower")

local saved_trained_wp = T.train_wordpiece(wp_training_corpora.basic, wp_training_fixtures.cases[1].options)
local reconstructed_trained_wp = T.WordPiece(saved_trained_wp:state_dict())
list_equal(reconstructed_trained_wp:state_dict().tokens, saved_trained_wp:state_dict().tokens,
    "trained WordPiece state reconstruction")
list_equal(reconstructed_trained_wp:tokenize("lowest unaffable"), saved_trained_wp:tokenize("lowest unaffable"),
    "trained WordPiece reconstructed tokenization")
local trained_wp_path = os.tmpname()
sm.checkpoint.save(trained_wp_path, { tokenizer = saved_trained_wp }, { overwrite = true })
local restored_trained_wp = T.WordPiece({ vocab = { "[UNK]", "[CLS]", "[SEP]", "other" } })
assert(restored_trained_wp:vocab_size() ~= saved_trained_wp:vocab_size())
sm.checkpoint.load(trained_wp_path, { tokenizer = restored_trained_wp })
os.remove(trained_wp_path)
assert(restored_trained_wp:vocab_size() == saved_trained_wp:vocab_size())
list_equal(restored_trained_wp:state_dict().tokens, saved_trained_wp:state_dict().tokens,
    "trained WordPiece checkpoint restore")

check.fails("WordPiece training expects an array", function() T.train_wordpiece(5, { vocab_size = 10 }) end)
check.fails("WordPiece training expects at least one text", function() T.train_wordpiece({}, { vocab_size = 10 }) end)
check.fails("WordPiece training vocab_size must be a positive", function()
    T.train_wordpiece({ "a" }, { vocab_size = 0 })
end)
check.fails("WordPiece training vocab_size must be a positive", function()
    T.train_wordpiece({ "a" }, { vocab_size = 2.5 })
end)
check.fails("WordPiece training min_frequency must be a nonnegative", function()
    T.train_wordpiece({ "a" }, { vocab_size = 10, min_frequency = -1 })
end)
check.fails("WordPiece training do_lower_case must be a boolean", function()
    T.train_wordpiece({ "a" }, { vocab_size = 10, do_lower_case = 1 })
end)
check.fails("WordPiece training strip_accents must be a boolean", function()
    T.train_wordpiece({ "a" }, { vocab_size = 10, strip_accents = "yes" })
end)
check.fails("WordPiece training tokenize_chinese_chars must be a boolean", function()
    T.train_wordpiece({ "a" }, { vocab_size = 10, tokenize_chinese_chars = 0 })
end)
check.fails("WordPiece training max_input_chars_per_word must be a positive", function()
    T.train_wordpiece({ "a" }, { vocab_size = 10, max_input_chars_per_word = 0 })
end)
check.fails("WordPiece training never_split must be a dense array", function()
    T.train_wordpiece({ "a" }, { vocab_size = 10, never_split = "a" })
end)
check.fails("WordPiece training never_split must be a dense array", function()
    T.train_wordpiece({ "a" }, { vocab_size = 10, never_split = { a = "a" } })
end)
check.fails("WordPiece training never_split entries must be non-empty strings", function()
    T.train_wordpiece({ "a" }, { vocab_size = 10, never_split = { "" } })
end)
check.fails("WordPiece training special_tokens must be a dense array", function()
    T.train_wordpiece({ "a" }, { vocab_size = 10, special_tokens = { x = 1 } })
end)
check.fails("WordPiece training special tokens must be non-empty strings", function()
    T.train_wordpiece({ "a" }, { vocab_size = 10, special_tokens = { "" } })
end)
check.fails("WordPiece training initial_alphabet entry must be a single Unicode character", function()
    T.train_wordpiece({ "a" }, { vocab_size = 10, initial_alphabet = { "ab" } })
end)
check.fails("WordPiece training initial_alphabet entry must be a single Unicode character", function()
    T.train_wordpiece({ "a" }, { vocab_size = 10, initial_alphabet = { "" } })
end)
check.fails("WordPiece training limit_alphabet must be a positive", function()
    T.train_wordpiece({ "a" }, { vocab_size = 10, limit_alphabet = 0 })
end)
check.fails("WordPiece training limit_alphabet must be at least the initial alphabet size", function()
    T.train_wordpiece({ "a" }, { vocab_size = 10, initial_alphabet = { "a", "b" }, limit_alphabet = 1 })
end)
check.fails("WordPiece training unk_token must be a non-empty string or false", function()
    T.train_wordpiece({ "a" }, { vocab_size = 10, unk_token = "" })
end)
check.fails("unknown train_wordpiece option", function()
    T.train_wordpiece({ "a" }, { vocab_size = 10, typo = true })
end)
check.fails("WordPiece training vocab_size 1 is smaller than the initial vocabulary", function()
    T.train_wordpiece({ "a" }, {
        vocab_size = 1, special_tokens = { "[UNK]" }, sep_token = false, pad_token = false,
        cls_token = false, mask_token = false,
    })
end)
check.fails("WordPiece vocab must contain at least one token", function()
    T.train_wordpiece({ "zzzzzz" }, {
        vocab_size = 10, max_input_chars_per_word = 3, special_tokens = {}, unk_token = false,
        sep_token = false, pad_token = false, cls_token = false, mask_token = false,
    })
end)

-- WordPiece tokenization, special tokens, normalization, decoding
local wordpiece_vocab = {
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "un", "##aff", "##able",
    "play", "##ing", "cafe", "!", ",", ".", "not", "##able", "你", "好",
}
-- remove accidental duplicate "##able" in the literal above for clean vocabulary
wordpiece_vocab = {
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "un", "##aff", "##able",
    "play", "##ing", "cafe", "!", ",", ".", "not", "you", "你", "好",
}
local wp = T.WordPiece({ vocab = wordpiece_vocab })
list_equal(wp:tokenize("unaffable"), { "un", "##aff", "##able" }, "unaffable")
list_equal(wp:tokenize("playing"), { "play", "##ing" }, "playing")
list_equal(wp:tokenize("Hello, world!"), { "hello", ",", "world", "!" }, "basic tokenization")
list_equal(wp:tokenize("Café!"), { "cafe", "!" }, "accent stripping")
list_equal(wp:tokenize("你好"), { "你", "好" }, "Chinese character splitting")
local wp_ids = wp:encode("Hello, unaffable world!")
list_equal(wp_ids, { 3, 6, 15, 8, 9, 10, 7, 14, 4 }, "WordPiece encode")
assert(wp:decode(wp_ids) == "[CLS] hello , unaffable world ! [SEP]")
assert(wp:decode(wp_ids, { skip_special_tokens = true }) == "hello , unaffable world !")
assert(wp:decode({ 3, 8, 9, 10, 4 }) == "[CLS] unaffable [SEP]")
list_equal(wp:encode("Hello, world!", { add_special_tokens = false }), { 6, 15, 7, 14 }, "no special tokens")
local wp_truncated = wp:encode("Hello, world!", { max_length = 4 })
list_equal(wp_truncated, { 3, 6, 15, 4 }, "WordPiece truncation")
check.fails("smaller than the added special tokens", function() wp:encode("hello", { max_length = 1 }) end)
assert(wp:decode(wp:encode("zzzz")) == "[CLS] [UNK] [SEP]")
local wp_accents = T.WordPiece({ vocab = { "[UNK]", "[CLS]", "[SEP]", "ε", "е", "##λ" } })
list_equal(wp_accents:tokenize("Έλ"), { "ε", "##λ" }, "Greek accent stripping")
list_equal(wp_accents:tokenize("Ё"), { "е" }, "Cyrillic accent stripping")
local wp_cased = T.WordPiece({
    vocab = { "[UNK]", "[CLS]", "[SEP]", "Hello", "hello" }, do_lower_case = false,
})
list_equal(wp_cased:tokenize("Hello hello"), { "Hello", "hello" }, "cased WordPiece")
local wp_no_special = T.WordPiece({
    vocab = { "hello", "world", "[UNK]" }, unk_token = "[UNK]", cls_token = false, sep_token = false,
})
list_equal(wp_no_special:encode("hello world", { add_special_tokens = false }), { 1, 2 }, "WordPiece minimal")
check.fails("cls_token is not in vocabulary", function() wp_no_special:encode("hello") end)
local wp_never = T.WordPiece({
    vocab = { "[UNK]", "[CLS]", "[SEP]", "hello", "world", "hello-world" },
    never_split = { "hello-world" },
})
list_equal(wp_never:tokenize("hello-world hello"), { "hello-world", "hello" }, "never_split")
local wp_chars = T.WordPiece({ vocab = { "[UNK]", "[CLS]", "[SEP]", "ab", "##c" }, max_input_chars_per_word = 2 })
list_equal(wp_chars:tokenize("abc"), { "[UNK]" }, "max chars")
local wp_batch = wp:encode_batch({ "hello", "world!" })
list_equal(wp:decode_batch(wp_batch, { skip_special_tokens = true }), { "hello", "world !" }, "WordPiece batch")

local saved_wp = wp:state_dict()
local loaded_wp = T.WordPiece(saved_wp)
assert(loaded_wp:decode(loaded_wp:encode("Hello, unaffable world!")) == wp:decode(wp:encode("Hello, unaffable world!")))
-- Checkpoint restore for WordPiece
local path2 = os.tmpname()
sm.checkpoint.save(path2, { tokenizer = wp }, { overwrite = true })
local restored_wp = T.WordPiece({ vocab = { "[UNK]", "[CLS]", "[SEP]", "other" } })
assert(restored_wp:vocab_size() ~= wp:vocab_size())
sm.checkpoint.load(path2, { tokenizer = restored_wp })
os.remove(path2)
assert(restored_wp:vocab_size() == wp:vocab_size())
assert(restored_wp:decode(restored_wp:encode("Hello!")) == wp:decode(wp:encode("Hello!")))

-- Integration with Snowmoon one-based embeddings
local encoded_ids = trained:encode(text:lower())
local embedding = sm.nn.Embedding(trained:vocab_size(), 4, 7)
local index_tensor = sm.indices(encoded_ids, { #encoded_ids })
local embedded = embedding(index_tensor)
assert(embedded:shape()[1] == #encoded_ids and embedded:shape()[2] == 4)
local wp_embedding = sm.nn.Embedding(wp:vocab_size(), 4, 8)
assert(wp_embedding(sm.indices(wp:encode("hello"), nil)):shape()[2] == 4)

-- Validation errors
check.fails("BPE requires a vocab", function() T.BPE({}) end)
check.fails("vocab must contain at least one token", function() T.BPE({ vocab = {} }) end)
check.fails("duplicate token", function() T.BPE({ vocab = { "a", "a" } }) end)
check.fails("dense starting at 1", function() T.BPE({ vocab = { a = 2 } }) end)
check.fails("positive one-based integers", function() T.BPE({ vocab = { a = 0 } }) end)
check.fails("non-empty strings", function() T.BPE({ vocab = { "" } }) end)
check.fails("unknown BPE option", function() T.BPE({ vocab = { "a" }, typo = true }) end)
check.fails("byte_level must be a boolean", function() T.BPE({ vocab = { "a" }, byte_level = "yes" }) end)
check.fails("requires bos_token in vocab", function()
    T.BPE({ vocab = { "a" }, add_bos_token = true })
end)
check.fails("token is not in vocabulary", function() bpe:token_to_id("missing") end)
check.fails("token id is out of range", function() bpe:id_to_token(0) end)
check.fails("BPE tokenize expects a string", function() bpe:tokenize(5) end)
check.fails("BPE decode expects an ID array", function() bpe:decode("x") end)
check.fails("BPE training expects an array", function() T.train_bpe(5, { vocab_size = 256 }) end)
check.fails("at least one text", function() T.train_bpe({}, { vocab_size = 256 }) end)
check.fails("vocab_size must be a positive", function() T.train_bpe({ "a" }, { vocab_size = 0 }) end)
check.fails("min_frequency must be a positive", function() T.train_bpe({ "a" }, { vocab_size = 256, min_frequency = 0 }) end)
check.fails("smaller than the base vocabulary", function() T.train_bpe({ "a" }, { vocab_size = 100 }) end)
check.fails("unknown train_bpe option", function() T.train_bpe({ "a" }, { vocab_size = 256, extra = true }) end)
check.fails("WordPiece requires a vocab", function() T.WordPiece({}) end)
check.fails("do_lower_case must be a boolean", function() T.WordPiece({ vocab = { "a" }, do_lower_case = 1 }) end)
check.fails("max_input_chars_per_word must be a positive", function()
    T.WordPiece({ vocab = { "a" }, max_input_chars_per_word = 0 })
end)
check.fails("unknown WordPiece option", function() T.WordPiece({ vocab = { "a" }, typo = true }) end)
check.fails("WordPiece tokenize expects a string", function() wp:tokenize(nil) end)
check.fails("token id is out of range", function() wp:id_to_token(99) end)


-- Added tokens and file loading (fixtures generated with HuggingFace tokenizers 1.0.0)
local function read_file(path)
    local file = assert(io.open(path, "rb"))
    local content = file:read("*a")
    file:close()
    return content
end

local function write_file(path, content)
    local file = assert(io.open(path, "wb"))
    assert(file:write(content))
    file:close()
end

local function temporary_directory()
    local path = os.tmpname()
    assert(os.remove(path))
    local status = os.execute("mkdir -p '" .. path .. "'")
    assert(status == 0 or status == true, "could not create temporary directory")
    return path
end

local function remove_directory(path)
    os.execute("rm -rf '" .. path .. "'")
end

local function sandbox(name)
    local path = os.tmpname()
    assert(os.remove(path))
    local status = os.execute("mkdir -p '" .. path .. "'")
    assert(status == 0 or status == true, "could not create sandbox")
    return path .. "/" .. name
end

local fixtures = dofile("tests/fixtures/tokenizer.lua")
local bpe_dir = "tests/fixtures/tokenizer/bpe"
local wordpiece_dir = "tests/fixtures/tokenizer/wordpiece"
local file_bpe = T.from_pretrained(bpe_dir)
assert(file_bpe:vocab_size() == 266)
local file_bpe_state = file_bpe:state_dict()
assert(#file_bpe_state.added_tokens == 6)
for _, case in ipairs(fixtures.bpe) do
    local ids = file_bpe:encode(case.text, { add_special_tokens = false })
    list_equal(file_bpe:tokenize(case.text), case.tokens, "file BPE tokens " .. case.text)
    local ids0 = {}
    for index, id in ipairs(ids) do ids0[index] = id - 1 end
    list_equal(ids0, case.ids0, "file BPE ids " .. case.text)
    assert(file_bpe:decode(ids, { skip_special_tokens = true }) == case.skip)
    assert(file_bpe:decode(ids, { skip_special_tokens = false }) == case.all)
end
local file_bpe_copy = T.BPE(file_bpe_state)
assert(file_bpe_copy:vocab_size() == file_bpe:vocab_size())
list_equal(file_bpe_copy:encode("a XTOK b", { add_special_tokens = false }),
    file_bpe:encode("a XTOK b", { add_special_tokens = false }), "BPE state round trip with added tokens")
local file_path = os.tmpname()
sm.checkpoint.save(file_path, { tokenizer = file_bpe }, { overwrite = true })
local checkpointed_bpe = T.BPE({ vocab = { "x" } })
sm.checkpoint.load(file_path, { tokenizer = checkpointed_bpe })
os.remove(file_path)
list_equal(checkpointed_bpe:encode("YTOK next", { add_special_tokens = false }),
    file_bpe:encode("YTOK next", { add_special_tokens = false }), "BPE checkpoint with added tokens")
local before_invalid = checkpointed_bpe:state_dict()
local invalid_state = checkpointed_bpe:state_dict()
invalid_state.added_tokens = { { content = "bad", lstrip = "yes" } }
check.fails("lstrip must be a boolean", function() checkpointed_bpe:load_state_dict(invalid_state) end)
assert(checkpointed_bpe:vocab_size() == #before_invalid.tokens,
    "failed tokenizer state load must not mutate the tokenizer")
check.fails("added token option: typo", function()
    T.BPE({ vocab = { "a" }, added_tokens = { { content = "x", typo = true } } })
end)
check.fails("duplicate token", function()
    T.BPE({ vocab = { "a" }, added_tokens = { "x", "x" } })
end)
check.fails("content must be a non-empty string", function()
    T.BPE({ vocab = { "a" }, added_tokens = { { content = "" } } })
end)
check.fails("special must be a boolean", function()
    T.BPE({ vocab = { "a" }, added_tokens = { { content = "x", special = 1 } } })
end)
check.fails("already special", function()
    T.BPE({ vocab = { "<|endoftext|>", "a" }, added_tokens = { { content = "<|endoftext|>", special = false } } })
end)

local wordpiece_file = T.from_pretrained(wordpiece_dir)
assert(wordpiece_file:vocab_size() == 17 and #wordpiece_file:state_dict().added_tokens == 7)
for _, case in ipairs(fixtures.wordpiece) do
    local ids = wordpiece_file:encode(case.text, { add_special_tokens = false })
    local ids0 = {}
    for index, id in ipairs(ids) do ids0[index] = id - 1 end
    list_equal(ids0, case.ids0, "file WordPiece ids " .. case.text)
    local full = wordpiece_file:encode(case.text)
    local full0 = {}
    for index, id in ipairs(full) do full0[index] = id - 1 end
    list_equal(full0, case.with_special_ids0, "file WordPiece special ids " .. case.text)
    assert(wordpiece_file:decode(full, { skip_special_tokens = true }) == case.skip)
    assert(wordpiece_file:decode(full, { skip_special_tokens = false }) == case.all)
end
local wordpiece_copy = T.WordPiece(wordpiece_file:state_dict())
list_equal(wordpiece_copy:encode("Hello FOOTOK"), wordpiece_file:encode("Hello FOOTOK"),
    "WordPiece state round trip with added tokens")

-- Direct file loaders, options, BOM, CRLF, and legacy added_tokens.json
local direct_bpe = T.load_bpe(bpe_dir .. "/vocab.json", bpe_dir .. "/merges.txt")
assert(direct_bpe:vocab_size() == 261)
local direct_added = T.load_bpe(bpe_dir .. "/vocab.json", bpe_dir .. "/merges.txt", {
    added_tokens = { { content = "foobar", special = false }, { content = "qzw", single_word = true } },
})
assert(direct_added:vocab_size() == 263)
list_equal(direct_added:encode("foobar qzw", { add_special_tokens = false }), { 262, 33, 263 },
    "direct BPE added tokens")
local prefixed_bpe = T.load_bpe(bpe_dir .. "/vocab.json", bpe_dir .. "/merges.txt", { add_prefix_space = true })
for _, case in ipairs(fixtures.bpe_prefix_space) do
    local ids = prefixed_bpe:encode(case.text, { add_special_tokens = false })
    local ids0 = {}
    for index, id in ipairs(ids) do ids0[index] = id - 1 end
    list_equal(ids0, case.ids0, "BPE load_bpe prefix space " .. case.text)
end
local direct_wp = T.load_wordpiece(wordpiece_dir .. "/vocab.txt")
assert(direct_wp:vocab_size() == 15)
local no_lower_wp = T.load_wordpiece(wordpiece_dir .. "/vocab.txt", { do_lower_case = false })
list_equal(no_lower_wp:encode("Hello", { add_special_tokens = false }), { 2 }, "cased WordPiece file")
local added_wp = T.load_wordpiece(wordpiece_dir .. "/vocab.txt", {
    added_tokens = { { content = "NEWTOK", normalized = true }, { content = "AT", special = true, lstrip = true, rstrip = true, single_word = true } },
})
list_equal(added_wp:encode("newtok AT xATy", { add_special_tokens = false }), { 16, 17, 2 },
    "WordPiece normalized and flagged added tokens")
assert(added_wp:decode(added_wp:encode("newtok AT", { add_special_tokens = false }), { skip_special_tokens = true }) == "NEWTOK")

local vocab_text = read_file(bpe_dir .. "/vocab.json")
local merges_text = read_file(bpe_dir .. "/merges.txt"):gsub("\n", "\r\n")
local vocab_tmp, merges_tmp = os.tmpname(), os.tmpname()
write_file(vocab_tmp, "\239\187\191" .. vocab_text)
write_file(merges_tmp, "\239\187\191" .. merges_text)
local bom_bpe = T.load_bpe(vocab_tmp, merges_tmp, { added_tokens = { "foobar" } })
list_equal(bom_bpe:encode("foobar", { add_special_tokens = false }), { 262 }, "BOM/CRLF BPE files")
local wp_tmp = os.tmpname()
write_file(wp_tmp, "\239\187\191" .. read_file(wordpiece_dir .. "/vocab.txt"):gsub("\n", "\r\n"))
local crlf_wp = T.load_wordpiece(wp_tmp)
assert(crlf_wp:vocab_size() == 15 and crlf_wp:decode(crlf_wp:encode("Hello")) == "[CLS] hello [SEP]")
os.remove(vocab_tmp); os.remove(merges_tmp); os.remove(wp_tmp)

-- Loader and configuration validation
local tiny_vocab, tiny_merges = os.tmpname(), os.tmpname()
write_file(tiny_vocab, '{"a":0,"b":1,"ab":2}')
write_file(tiny_merges, "#version: 0.2\na b\n")
local tiny_file = T.load_bpe(tiny_vocab, tiny_merges)
list_equal(tiny_file:encode("ab", { add_special_tokens = false }), { 3 }, "minimal file BPE")
check.fails("could not read BPE vocab", function() T.load_bpe("/no/such/vocab.json", tiny_merges) end)
write_file(tiny_merges, "#version: 0.2\na b\nc\n")
check.fails("invalid BPE merges line 3", function() T.load_bpe(tiny_vocab, tiny_merges) end)
write_file(tiny_merges, "#version: 0.2\na b c\n")
check.fails("invalid BPE merges line 2", function() T.load_bpe(tiny_vocab, tiny_merges) end)
write_file(tiny_merges, "#version: 0.2\n\n")
check.fails("invalid BPE merges line 2", function() T.load_bpe(tiny_vocab, tiny_merges) end)
write_file(tiny_merges, "#version: 0.2\na b\na b\n")
check.fails("duplicate pair", function() T.load_bpe(tiny_vocab, tiny_merges) end)
write_file(tiny_merges, "#version: 0.2\na c\n")
check.fails("token missing from vocab", function() T.load_bpe(tiny_vocab, tiny_merges) end)
write_file(tiny_vocab, '{"a":0,"b":1}')
write_file(tiny_merges, "#version: 0.2\na b\n")
check.fails("merge result is missing from vocab: ab", function() T.load_bpe(tiny_vocab, tiny_merges) end)
write_file(tiny_vocab, '{"a":0,"b":1,"ab":2}')
write_file(tiny_vocab, '{"a":0,"b":0}')
check.fails("duplicate ID", function() T.load_bpe(tiny_vocab, tiny_merges) end)
write_file(tiny_vocab, '{"a":0,"b":2}')
check.fails("dense starting at zero", function() T.load_bpe(tiny_vocab, tiny_merges) end)
write_file(tiny_vocab, '{"a":-1}')
check.fails("non-negative exact integers", function() T.load_bpe(tiny_vocab, tiny_merges) end)
write_file(tiny_vocab, '{}')
check.fails("at least one token", function() T.load_bpe(tiny_vocab, tiny_merges) end)
write_file(tiny_vocab, '{bad')
check.fails("invalid BPE vocab JSON", function() T.load_bpe(tiny_vocab, tiny_merges) end)
write_file(tiny_vocab, '[1,2]')
check.fails("must be an object", function() T.load_bpe(tiny_vocab, tiny_merges) end)
os.remove(tiny_vocab); os.remove(tiny_merges)

local wp_empty, wp_duplicate, wp_blank = os.tmpname(), os.tmpname(), os.tmpname()
write_file(wp_empty, "")
check.fails("vocab file is empty", function() T.load_wordpiece(wp_empty) end)
write_file(wp_duplicate, "a\nb\na\n")
check.fails("duplicate token: a", function() T.load_wordpiece(wp_duplicate) end)
write_file(wp_blank, "a\n\nb\n")
check.fails("line 2 is empty", function() T.load_wordpiece(wp_blank) end)
os.remove(wp_empty); os.remove(wp_duplicate); os.remove(wp_blank)

local missing_dir = temporary_directory()
check.fails("must contain vocab.json and merges.txt or vocab.txt", function() T.from_pretrained(missing_dir) end)
write_file(missing_dir .. "/tokenizer.json", "{}")
check.fails("tokenizer.json model", function() T.from_pretrained(missing_dir) end)
check.fails("tokenizer.json model", function() T.from_pretrained(missing_dir, { kind = "bpe" }) end)
os.remove(missing_dir .. "/tokenizer.json")
write_file(missing_dir .. "/tokenizer.model", "")
check.fails("SentencePiece model is empty", function() T.from_pretrained(missing_dir) end)
os.remove(missing_dir .. "/tokenizer.model")
write_file(missing_dir .. "/vocab.json", '{"a":0,' .. '"b":1,"ab":2}')
write_file(missing_dir .. "/merges.txt", "#version: 0.2\na b\n")
write_file(missing_dir .. "/vocab.txt", "a\nb\n")
check.fails("ambiguous tokenizer directory", function() T.from_pretrained(missing_dir) end)
assert(T.from_pretrained(missing_dir, { kind = "bpe" }):vocab_size() == 3)
assert(T.from_pretrained(missing_dir, { kind = "wordpiece" }):vocab_size() == 2)
check.fails("kind must be 'bpe', 'wordpiece', or 'sentencepiece'", function() T.from_pretrained(missing_dir, { kind = "other" }) end)
check.fails("unknown from_pretrained option", function() T.from_pretrained(missing_dir, { typo = true }) end)
assert(not pcall(T.from_pretrained, bpe_dir, { kind = "wordpiece" }))
assert(not pcall(T.from_pretrained, wordpiece_dir, { kind = "bpe" }))
remove_directory(missing_dir)

-- SentencePiece from_pretrained detection, config metadata, and validation
local sp_model_path = "tests/fixtures/tokenizer/sentencepiece/bpe.model"
local sp_model_bytes = read_file(sp_model_path)
local sp_direct = T.load_sentencepiece(sp_model_path)
local sp_dir = temporary_directory()
write_file(sp_dir .. "/tokenizer.model", sp_model_bytes)
local sp_auto = T.from_pretrained(sp_dir)
assert(sp_auto:vocab_size() == sp_direct:vocab_size(), "SentencePiece from_pretrained vocab size")
list_equal(sp_auto:encode("hello snow moon"), sp_direct:encode("hello snow moon"),
    "SentencePiece from_pretrained auto tokenizer.model")
assert(sp_auto:decode(sp_auto:encode("hello snow moon")) == "hello snow moon",
    "SentencePiece from_pretrained decode")
write_file(sp_dir .. "/tokenizer.json", "{}")
local sp_with_json = T.from_pretrained(sp_dir)
list_equal(sp_with_json:encode("hello"), sp_direct:encode("hello"),
    "SentencePiece from_pretrained ignores tokenizer.json when model is present")
os.remove(sp_dir .. "/tokenizer.json")
write_file(sp_dir .. "/tokenizer_config.json",
    '{"add_bos_token":true,"add_eos_token":false,"bos_token":"<s>","eos_token":"</s>","unk_token":"<unk>",'
    .. '"legacy":true,"sp_model_kwargs":{},"use_default_system_prompt":true,"model_max_length":2048,'
    .. '"tokenizer_class":"LlamaTokenizer","clean_up_tokenization_spaces":false,'
    .. '"added_tokens_decoder":{"0":{"content":"<unk>"},"1":{"content":"<s>"},"2":{"content":"</s>"}}}')
write_file(sp_dir .. "/special_tokens_map.json", '{"bos_token":"<s>","eos_token":"</s>","unk_token":"<unk>"}')
local sp_configured = T.from_pretrained(sp_dir)
local sp_wrapped = T.load_sentencepiece(sp_model_path, { add_bos_token = true })
list_equal(sp_configured:encode("hello snow"), sp_wrapped:encode("hello snow"),
    "SentencePiece from_pretrained config add_bos_token")
local sp_no_bos = sp_configured:encode("hello snow", { add_special_tokens = false })
assert(sp_no_bos[1] ~= sp_configured:bos_id(), "SentencePiece add_special_tokens=false omits BOS")
list_equal(sp_no_bos, sp_direct:encode("hello snow"),
    "SentencePiece from_pretrained add_special_tokens=false matches direct load")
write_file(sp_dir .. "/special_tokens_map.json", '{}')
check.fails("SentencePiece tokenizer_config.json cannot disable model bos_token", function()
    write_file(sp_dir .. "/tokenizer_config.json", '{"add_bos_token":false,"bos_token":null}')
    T.from_pretrained(sp_dir)
end)
write_file(sp_dir .. "/tokenizer_config.json", '{"bos_token":"</s>"}')
check.fails("SentencePiece tokenizer_config.json bos_token conflicts with model token: </s>", function()
    T.from_pretrained(sp_dir)
end)
write_file(sp_dir .. "/tokenizer_config.json", '{"typo":true}')
check.fails("unsupported tokenizer_config.json option: typo", function()
    T.from_pretrained(sp_dir)
end)
write_file(sp_dir .. "/tokenizer_config.json", '{"sp_model_kwargs":{"alpha":0.1}}')
check.fails("sp_model_kwargs are not supported", function() T.from_pretrained(sp_dir) end)
write_file(sp_dir .. "/tokenizer_config.json", '{"extra_ids":5}')
check.fails("extra_ids > 0 is not supported", function() T.from_pretrained(sp_dir) end)
write_file(sp_dir .. "/tokenizer_config.json", '{"legacy":"yes"}')
check.fails("SentencePiece tokenizer_config.json legacy must be a boolean", function() T.from_pretrained(sp_dir) end)
write_file(sp_dir .. "/tokenizer_config.json", '{"added_tokens_decoder":{"3":{"content":"<broken>"}}}')
check.fails("SentencePiece added_tokens_decoder entry 3 does not match model vocabulary", function()
    T.from_pretrained(sp_dir)
end)
write_file(sp_dir .. "/tokenizer_config.json", '{}')
write_file(sp_dir .. "/added_tokens.json", '{"<broken>":3}')
check.fails("SentencePiece added_tokens.json entry <broken> does not match model vocabulary", function()
    T.from_pretrained(sp_dir)
end)
write_file(sp_dir .. "/added_tokens.json", '{"<s>":1}')
local sp_legacy_added = T.from_pretrained(sp_dir)
list_equal(sp_legacy_added:encode("hello"), sp_direct:encode("hello"),
    "SentencePiece from_pretrained matching added_tokens.json")
os.remove(sp_dir .. "/added_tokens.json")
write_file(sp_dir .. "/special_tokens_map.json", '{"additional_special_tokens":["<broken>"]}')
check.fails("SentencePiece additional special token is not in the model vocabulary: <broken>", function()
    T.from_pretrained(sp_dir)
end)
os.remove(sp_dir .. "/special_tokens_map.json")
write_file(sp_dir .. "/spiece.model", sp_model_bytes)
check.fails("ambiguous SentencePiece model files in", function() T.from_pretrained(sp_dir) end)
os.remove(sp_dir .. "/tokenizer.model")
local sp_spiece = T.from_pretrained(sp_dir)
list_equal(sp_spiece:encode("snowmoon"), sp_direct:encode("snowmoon"),
    "SentencePiece from_pretrained spiece.model")
local sp_explicit = T.from_pretrained(sp_dir, { kind = "sentencepiece" })
assert(sp_explicit:vocab_size() == sp_direct:vocab_size())
os.remove(sp_dir .. "/spiece.model")
check.fails("must contain vocab.json and merges.txt", function() T.from_pretrained(sp_dir) end)
check.fails("missing SentencePiece model file in", function()
    T.from_pretrained(sp_dir, { kind = "sentencepiece" })
end)
write_file(sp_dir .. "/vocab.txt", "a\nb\n")
write_file(sp_dir .. "/spiece.model", sp_model_bytes)
check.fails("ambiguous tokenizer directory", function() T.from_pretrained(sp_dir) end)
assert(T.from_pretrained(sp_dir, { kind = "wordpiece" }):vocab_size() == 2)
remove_directory(sp_dir)

local sp_vocab_spm_dir = temporary_directory()
write_file(sp_vocab_spm_dir .. "/vocabulary.spm", sp_model_bytes)
list_equal(T.from_pretrained(sp_vocab_spm_dir):encode("hello"), sp_direct:encode("hello"),
    "SentencePiece from_pretrained KerasHub vocabulary.spm file name")
remove_directory(sp_vocab_spm_dir)

local config_dir = temporary_directory()
write_file(config_dir .. "/vocab.json", '{"a":0,"b":1,"ab":2}')
write_file(config_dir .. "/merges.txt", "#version: 0.2\na b\n")
write_file(config_dir .. "/tokenizer_config.json", '{"do_lower_case":true}')
check.fails("not supported for bpe", function() T.from_pretrained(config_dir) end)
write_file(config_dir .. "/tokenizer_config.json", '{"typo":true}')
check.fails("unsupported tokenizer_config.json option: typo", function() T.from_pretrained(config_dir) end)
write_file(config_dir .. "/tokenizer_config.json", '{"unk_token":"a"}')
write_file(config_dir .. "/special_tokens_map.json", '{"unk_token":"b"}')
check.fails("conflicting unk_token definitions", function() T.from_pretrained(config_dir) end)
write_file(config_dir .. "/special_tokens_map.json", '{"unk_token":"a"}')
write_file(config_dir .. "/tokenizer_config.json", '{"added_tokens_decoder":{"01":{"content":"c"}}}')
check.fails("must not have leading zeros", function() T.from_pretrained(config_dir) end)
write_file(config_dir .. "/tokenizer_config.json", '{"added_tokens_decoder":{"4":{"content":"c"}}}')
check.fails("expected 3", function() T.from_pretrained(config_dir) end)
write_file(config_dir .. "/tokenizer_config.json", '{"added_tokens_decoder":{"3":{"content":"c"},"5":{"content":"d"}}}')
check.fails("expected 4", function() T.from_pretrained(config_dir) end)
write_file(config_dir .. "/tokenizer_config.json", '{"added_tokens_decoder":{"1":{"content":"a"}}}')
check.fails("expected 0", function() T.from_pretrained(config_dir) end)
write_file(config_dir .. "/tokenizer_config.json", '{"added_tokens_decoder":{"1":{"content":"x"}}}')
check.fails("below base vocabulary size 3", function() T.from_pretrained(config_dir) end)
write_file(config_dir .. "/tokenizer_config.json", '{"added_tokens_decoder":{"3":{"content":"c","special":true}}}')
write_file(config_dir .. "/added_tokens.json", '{"c":4}')
check.fails("conflicting added token ID", function() T.from_pretrained(config_dir) end)
write_file(config_dir .. "/added_tokens.json", '{"c":3}')
local configured = T.from_pretrained(config_dir)
assert(configured:vocab_size() == 4 and configured:token_to_id("c") == 4)
remove_directory(config_dir)

local extra_dir = temporary_directory()
write_file(extra_dir .. "/vocab.json", '{"a":0,"b":1,"ab":2}')
write_file(extra_dir .. "/merges.txt", "#version: 0.2\na b\n")
write_file(extra_dir .. "/tokenizer_config.json",
    '{"byte_level":false,"extra_special_tokens":["<extra>"],"additional_special_tokens":["<more>"]}')
local extra_tokenizer = T.from_pretrained(extra_dir)
assert(extra_tokenizer:vocab_size() == 5)
list_equal(extra_tokenizer:encode("<more><extra>", { add_special_tokens = false }), { 4, 5 },
    "configured extra special tokens")
assert(extra_tokenizer:decode({ 4, 5 }, { skip_special_tokens = true }) == "")
check.fails("unknown load_bpe option", function()
    T.load_bpe(bpe_dir .. "/vocab.json", bpe_dir .. "/merges.txt", { vocab = { "a" } })
end)
check.fails("unknown load_wordpiece option", function()
    T.load_wordpiece(wordpiece_dir .. "/vocab.txt", { vocab = { "a" } })
end)
remove_directory(extra_dir)

-- Batch encoding: padding, truncation, attention/token-type masks, and tensors
local batch_fixtures = require("tests.fixtures.tokenizer_batch")
local batch_wp = T.from_pretrained("tests/fixtures/tokenizer/wordpiece")
local bpe_base_state = T.from_pretrained("tests/fixtures/tokenizer/bpe"):state_dict()
local batch_bpe = T.BPE({
    vocab = bpe_base_state.tokens, merges = bpe_base_state.merges, byte_level = true, lowercase = false,
    add_prefix_space = false, add_bos_token = true, add_eos_token = true,
    unk_token = "<|endoftext|>", bos_token = "<|endoftext|>", eos_token = "<|endoftext|>",
    special_tokens = {}, added_tokens = {},
})
for _, case in ipairs(batch_fixtures.cases) do
    local tokenizer_instance = case.kind == "wordpiece" and batch_wp or batch_bpe
    local encoded_batch = tokenizer_instance:encode_batch(case.texts, case.options)
    assert(#encoded_batch.input_ids == #case.input_ids, "batch fixture row count " .. case.name)
    for index = 1, #case.input_ids do
        list_equal(encoded_batch.input_ids[index], case.input_ids[index], "batch fixture input_ids " .. case.name)
        list_equal(encoded_batch.attention_mask[index], case.attention_mask[index],
            "batch fixture attention_mask " .. case.name)
        list_equal(encoded_batch.token_type_ids[index], case.token_type_ids[index],
            "batch fixture token_type_ids " .. case.name)
    end
end

local batch_legacy = batch_wp:encode_batch({ "hello", "café" })
assert(type(batch_legacy[1]) == "table" and batch_legacy[1][1] == 3, "legacy encode_batch list result")
local batch_defaults = batch_wp:encode_batch({ "Hello, unaffable world!", "hello" }, { padding = true })
assert(#batch_defaults.input_ids == 2 and #batch_defaults.input_ids[2] == 9)
assert(batch_defaults.input_ids[2][4] == 1 and batch_defaults.attention_mask[2][4] == 0)
assert(batch_defaults.token_type_ids[2][9] == 0)
local batch_no_masks = batch_wp:encode_batch({ "hello" }, {
    padding = false, return_attention_mask = false, return_token_type_ids = false,
})
assert(batch_no_masks.attention_mask == nil and batch_no_masks.token_type_ids == nil)
list_equal(batch_no_masks.input_ids[1], { 3, 6, 4 }, "batch masks disabled")
local batch_do_not_pad = batch_wp:encode_batch({ "hello", "café" }, { padding = "do_not_pad" })
assert(#batch_do_not_pad.input_ids[1] == 3 and #batch_do_not_pad.input_ids[2] == 3)
local batch_auto_trunc = batch_wp:encode_batch({ "Hello, unaffable world!", "hello" }, {
    padding = "longest", max_length = 5, pad_token_id = 1,
})
list_equal(batch_auto_trunc.input_ids[1], { 3, 6, 13, 8, 4 }, "batch max_length auto truncation")
list_equal(batch_auto_trunc.input_ids[2], { 3, 6, 4, 1, 1 }, "batch max_length auto truncation padding")
local batch_no_trunc = batch_wp:encode_batch({ "Hello, unaffable world!", "hello" }, {
    padding = "longest", max_length = 5, truncation = false,
})
assert(#batch_no_trunc.input_ids[1] == 9, "batch truncation=false keeps full sequence")
local batch_do_not_trunc = batch_wp:encode_batch({ "Hello, unaffable world!" }, {
    padding = "longest", max_length = 5, truncation = "do_not_truncate",
})
assert(#batch_do_not_trunc.input_ids[1] == 9, "batch truncation='do_not_truncate' keeps full sequence")
local batch_multiple_padded = batch_wp:encode_batch({ "hello" }, {
    padding = "max_length", max_length = 8, pad_to_multiple_of = 4,
})
assert(#batch_multiple_padded.input_ids[1] == 8 and batch_multiple_padded.input_ids[1][8] == 1)

local batch_device = (arg and arg[1]) or "cpu"
assert(batch_device == "cpu" or batch_device == "cuda", "tokenizer batch test device must be cpu or cuda")
local batch_tensors = batch_wp:encode_batch({ "hello", "café" }, {
    padding = "max_length", max_length = 5, return_tensors = "tensor", device = batch_device,
})
assert(batch_tensors.input_ids:shape()[1] == 2 and batch_tensors.input_ids:shape()[2] == 5)
assert(batch_tensors.input_ids:dtype() == "int64" and batch_tensors.input_ids:device() == batch_device)
list_equal(batch_tensors.input_ids:to_table({ flat = true }), { 3, 6, 4, 1, 1, 3, 11, 4, 1, 1 },
    "batch tensor input_ids")
list_equal(batch_tensors.attention_mask:to_table({ flat = true }), { 1, 1, 1, 0, 0, 1, 1, 1, 0, 0 },
    "batch tensor attention_mask")
list_equal(batch_tensors.token_type_ids:to_table({ flat = true }), { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    "batch tensor token_type_ids")
local same_length_tensors = batch_wp:encode_batch({ "hello", "café" }, {
    return_tensors = "tensor", device = batch_device, return_token_type_ids = false,
})
assert(same_length_tensors.input_ids:shape()[1] == 2 and same_length_tensors.input_ids:shape()[2] == 3)
assert(same_length_tensors.token_type_ids == nil and same_length_tensors.attention_mask:shape()[2] == 3)

do
    local full = batch_wp:encode("Hello, unaffable world!")
    local content = {}
    for index = 2, #full - 1 do content[#content + 1] = full[index] end
    local function window(start_index, count)
        local row = { 3 }
        for offset = 0, math.min(count, #content - start_index + 1) - 1 do
            row[#row + 1] = content[start_index + offset]
        end
        row[#row + 1] = 4
        return row
    end
    local overflow = batch_wp:encode_batch({ "Hello, unaffable world!", "hello" }, {
        padding = "max_length", truncation = true, max_length = 5,
        return_overflowing_tokens = true, stride = 1, pad_token_id = 1,
    })
    local expected_rows = {}
    local start_index = 1
    while start_index <= #content do
        local row = window(start_index, 3)
        expected_rows[#expected_rows + 1] = row
        if start_index + 2 >= #content then break end
        start_index = start_index + 2
    end
    expected_rows[#expected_rows + 1] = { 3, 6, 4 }
    assert(#overflow.input_ids == #expected_rows)
    local expected_mapping = {}
    for index = 1, #expected_rows - 1 do expected_mapping[index] = 1 end
    expected_mapping[#expected_rows] = 2
    list_equal(overflow.overflow_to_sample_mapping, expected_mapping, "overflow sample mapping")
    for index, row in ipairs(expected_rows) do
        local padded = {}
        for cursor = 1, 5 do padded[cursor] = row[cursor] or 1 end
        list_equal(overflow.input_ids[index], padded, "overflow window " .. index)
        local mask = {}
        for cursor = 1, 5 do mask[cursor] = cursor <= #row and 1 or 0 end
        list_equal(overflow.attention_mask[index], mask, "overflow window mask " .. index)
    end
    local tensor_overflow = batch_wp:encode_batch({ "hello", "café" }, {
        padding = "max_length", truncation = true, max_length = 4,
        return_overflowing_tokens = true, return_tensors = "tensor", device = batch_device,
        return_lengths = true,
    })
    assert(tensor_overflow.input_ids:shape()[1] == 2 and tensor_overflow.input_ids:shape()[2] == 4)
    list_equal(tensor_overflow.overflow_to_sample_mapping:to_table({ flat = true }), { 1, 2 },
        "overflow tensor mapping")
    list_equal(tensor_overflow.lengths:to_table({ flat = true }), { 3, 3 }, "overflow tensor lengths")
    check.fails("return_overflowing_tokens requires max_length and truncation", function()
        batch_wp:encode_batch({ "hello" }, { padding = false, return_overflowing_tokens = true })
    end)
    check.fails("stride requires return_overflowing_tokens", function()
        batch_wp:encode_batch({ "hello" }, { padding = false, stride = 1 })
    end)
    check.fails("stride must be a non-negative exact integer", function()
        batch_wp:encode_batch({ "hello" }, { padding = false, return_overflowing_tokens = true,
            max_length = 4, stride = -1 })
    end)
    check.fails("stride must be smaller than the available content length", function()
        batch_wp:encode_batch({ "hello" }, { padding = false, return_overflowing_tokens = true,
            max_length = 4, stride = 2 })
    end)
    check.fails("must leave room for content tokens", function()
        batch_wp:encode_batch({ "hello" }, { padding = false, return_overflowing_tokens = true,
            max_length = 2 })
    end)
end
check.fails("BPE encode_batch texts must be a dense array", function()
    batch_bpe:encode_batch({ a = "x" }, { padding = false })
end)
check.fails("WordPiece encode_batch expects at least one text", function()
    batch_wp:encode_batch({}, { padding = false })
end)
check.fails("WordPiece encode_batch texts must be strings", function()
    batch_wp:encode_batch({ 1 }, { padding = false })
end)
check.fails("unknown BPE encode_batch option: typo", function()
    batch_bpe:encode_batch({ "hello" }, { padding = false, typo = true })
end)
check.fails("WordPiece encode_batch add_special_tokens must be a boolean", function()
    batch_wp:encode_batch({ "hello" }, { padding = false, add_special_tokens = 1 })
end)
check.fails("WordPiece encode_batch padding must be", function()
    batch_wp:encode_batch({ "hello" }, { padding = "sideways" })
end)
check.fails("WordPiece encode_batch padding_side must be", function()
    batch_wp:encode_batch({ "hello" }, { padding = "longest", padding_side = "top" })
end)
check.fails("WordPiece encode_batch truncation_side must be", function()
    batch_wp:encode_batch({ "hello" }, { truncation = true, max_length = 4, truncation_side = "top" })
end)
check.fails("WordPiece encode_batch truncation must be", function()
    batch_wp:encode_batch({ "hello" }, { padding = false, truncation = "only_first", max_length = 4 })
end)
check.fails("WordPiece encode_batch max_length must be a positive", function()
    batch_wp:encode_batch({ "hello" }, { padding = false, truncation = true, max_length = 0 })
end)
check.fails("WordPiece encode_batch max_length is required when truncation is enabled", function()
    batch_wp:encode_batch({ "hello" }, { padding = false, truncation = true })
end)
check.fails("WordPiece encode_batch padding='max_length' requires max_length", function()
    batch_wp:encode_batch({ "hello" }, { padding = "max_length" })
end)
check.fails("WordPiece encode_batch pad_to_multiple_of must be a positive", function()
    batch_wp:encode_batch({ "hello" }, { padding = "longest", pad_to_multiple_of = 0 })
end)
check.fails("WordPiece encode_batch pad_to_multiple_of requires padding", function()
    batch_wp:encode_batch({ "hello" }, { return_attention_mask = true, padding = false, pad_to_multiple_of = 4 })
end)
check.fails("WordPiece encode_batch max_length must be a multiple of pad_to_multiple_of", function()
    batch_wp:encode_batch({ "hello" }, { padding = "max_length", max_length = 5, pad_to_multiple_of = 4 })
end)
check.fails("when truncation and padding are active", function()
    batch_wp:encode_batch({ "hello" }, {
        padding = "longest", truncation = true, max_length = 5, pad_to_multiple_of = 4,
    })
end)
check.fails("BPE encode_batch pad_token_id must be a one-based token ID", function()
    batch_bpe:encode_batch({ "!" }, { padding = "longest", pad_token_id = 0 })
end)
check.fails("BPE encode_batch pad_token_id must be a one-based token ID", function()
    batch_bpe:encode_batch({ "!" }, { padding = "longest", pad_token_id = 9999 })
end)
check.fails("BPE encode_batch padding requires pad_token_id or a pad_token", function()
    batch_bpe:encode_batch({ "!" }, { padding = "longest" })
end)
check.fails("WordPiece encode_batch return_attention_mask must be a boolean", function()
    batch_wp:encode_batch({ "hello" }, { padding = false, return_attention_mask = 1 })
end)
check.fails("WordPiece encode_batch return_token_type_ids must be a boolean", function()
    batch_wp:encode_batch({ "hello" }, { padding = false, return_token_type_ids = 1 })
end)
check.fails("WordPiece encode_batch return_tensors must be 'lua' or 'tensor'", function()
    batch_wp:encode_batch({ "hello" }, { padding = false, return_tensors = "np" })
end)
check.fails("WordPiece encode_batch device requires return_tensors='tensor'", function()
    batch_wp:encode_batch({ "hello" }, { padding = false, device = "cpu" })
end)
check.fails("expected device 'cpu'", function()
    batch_wp:encode_batch({ "hello" }, { padding = false, return_tensors = "tensor", device = "tpu" })
end)
local batch_int32 = batch_wp:encode_batch({ "hello", "café" }, {
    padding = true, return_tensors = "tensor", dtype = "int32",
})
assert(batch_int32.input_ids:dtype() == "int32" and batch_int32.attention_mask:dtype() == "int32"
    and batch_int32.token_type_ids:dtype() == "int32")
assert(batch_wp:encode_batch({ "hello", "café" }, {
    padding = true, return_tensors = "tensor", dtype = "int64",
}).input_ids:dtype() == "int64")
local batch_extra = batch_wp:encode_batch({ "hello", "world" }, {
    padding = "longest", return_lengths = true, return_special_tokens_mask = true,
})
assert(batch_extra.lengths[1] == 3 and batch_extra.lengths[2] == 3)
for row = 1, 2 do
    assert(table.concat(batch_extra.special_tokens_mask[row], ",") == "1,0,1", "WordPiece special mask row")
end
local batch_padded = batch_wp:encode_batch({ "hello", "Hello, world!" }, {
    padding = true, padding_side = "left", return_lengths = true, return_special_tokens_mask = true,
    return_tensors = "tensor", dtype = "int32",
})
assert(batch_padded.lengths:dtype() == "int32" and batch_padded.special_tokens_mask:dtype() == "int32")
local padded_width = batch_padded.input_ids:shape()[2]
assert(batch_padded.lengths:get(1) < padded_width and batch_padded.lengths:get(2) > batch_padded.lengths:get(1))
local special_row1 = batch_padded.special_tokens_mask:select(1, 1):to_table()
local ones = 0
for index = 1, padded_width do if tonumber(special_row1[index]) == 1 then ones = ones + 1 end end
assert(special_row1[1] == 0 and special_row1[padded_width] == 1 and ones == 2)
check.fails("encode_batch return_lengths must be a boolean", function()
    batch_wp:encode_batch({ "hello" }, { padding = false, return_lengths = 1 })
end)
check.fails("encode_batch return_special_tokens_mask must be a boolean", function()
    batch_wp:encode_batch({ "hello" }, { padding = false, return_special_tokens_mask = 1 })
end)
check.fails("encode_batch dtype must be 'int64' or 'int32'", function()
    batch_wp:encode_batch({ "hello" }, { padding = true, return_tensors = "tensor", dtype = "float32" })
end)
check.fails("encode_batch dtype requires return_tensors='tensor'", function()
    batch_wp:encode_batch({ "hello" }, { padding = true, dtype = "int32" })
end)
check.fails("WordPiece encode_batch max_length is smaller than the added special tokens", function()
    batch_wp:encode_batch({ "hello" }, { padding = "longest", truncation = true, max_length = 1 })
end)
check.fails("WordPiece encode_batch sequence length 9 exceeds max_length 5 without truncation", function()
    batch_wp:encode_batch({ "Hello, unaffable world!" }, {
        padding = "max_length", max_length = 5, truncation = false,
    })
end)
check.fails("cannot return tensors for variable-length sequences", function()
    batch_wp:encode_batch({ "hello", "Hello, unaffable world!" }, { return_tensors = "tensor" })
end)

-- Public normalized-text views for BPE and WordPiece.
local norm_bpe = T.train_bpe({ "Hello" }, { vocab_size = 260, lowercase = true })
assert(norm_bpe:normalize("  Café  ") == "  café  ")
local norm_bpe_cased = T.train_bpe({ "Hello" }, { vocab_size = 260, lowercase = false })
assert(norm_bpe_cased:normalize("  Café  ") == "  Café  ")
local norm_wp = T.WordPiece({ vocab = { "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world" } })
assert(norm_wp:normalize("  Hello\tWORLD  ") == "  hello world  ")
assert(norm_wp:normalize("你好") == " 你  好 ")
check.fails("BPE normalize expects a string", function() norm_bpe:normalize(1) end)
check.fails("WordPiece normalize expects a string", function() norm_wp:normalize({}) end)
do
    local text = "Hello world"
    local bpe_ids = norm_bpe:encode(text)
    local wp_ids = norm_wp:encode(text)
    local bpe_tensor = sm.indices(bpe_ids, { #bpe_ids }, { dtype = "int64" })
    local wp_tensor = sm.indices(wp_ids, { #wp_ids }, { dtype = "int64" })
    assert(norm_bpe:decode(bpe_tensor) == norm_bpe:decode(bpe_ids))
    assert(norm_wp:decode(wp_tensor) == norm_wp:decode(wp_ids))
    assert(table.concat(norm_bpe:convert_ids_to_tokens(bpe_tensor), "|")
        == table.concat(norm_bpe:convert_ids_to_tokens(bpe_ids), "|"))
    assert(table.concat(norm_wp:convert_ids_to_tokens(wp_tensor), "|")
        == table.concat(norm_wp:convert_ids_to_tokens(wp_ids), "|"))
    local bpe_batch = sm.indices({ 1, 2, 1, 1, 2, 1 }, { 2, 3 }, { dtype = "int64" })
    local wp_batch = sm.indices({ 1, 2, 1, 2 }, { 2, 2 }, { dtype = "int64" })
    list_equal(norm_bpe:decode_batch(bpe_batch), { norm_bpe:decode({ 1, 2, 1 }), norm_bpe:decode({ 1, 2, 1 }) }, "BPE tensor decode_batch")
    list_equal(norm_wp:decode_batch(wp_batch), { norm_wp:decode({ 1, 2 }), norm_wp:decode({ 1, 2 }) }, "WordPiece tensor decode_batch")
    check.fails("expects a 1D ID tensor", function() norm_bpe:decode(sm.indices({ 1, 2 }, { 1, 2 })) end)
    check.fails("expects a 1D ID tensor", function() norm_bpe:convert_ids_to_tokens(sm.indices({ 1, 2 }, { 1, 2 })) end)
    check.fails("expects a 2D ID tensor", function() norm_bpe:decode_batch(sm.indices({ 1, 2 }, { 2 })) end)
    check.fails("must use int32 or int64", function() norm_bpe:decode(sm.tensor({ 1.5 }, { 1 })) end)
end
assert(type(norm_bpe.batch_decode) == "function" and type(norm_wp.batch_decode) == "function")
list_equal(norm_bpe:batch_decode(norm_bpe:encode_batch({ "Hello" })), { norm_bpe:decode(norm_bpe:encode("Hello")) }, "BPE batch_decode")
list_equal(norm_wp:batch_decode(norm_wp:encode_batch({ "Hello world" })), { norm_wp:decode(norm_wp:encode("Hello world")) }, "WordPiece batch_decode")
assert(type(norm_bpe.tokenize_batch) == "function" and type(norm_wp.tokenize_batch) == "function")
assert(table.concat(norm_bpe:tokenize_batch({ "Hello" })[1], "|") == table.concat(norm_bpe:tokenize("Hello"), "|"))
assert(table.concat(norm_wp:tokenize_batch({ "Hello world" })[1], "|") == table.concat(norm_wp:tokenize("Hello world"), "|"))
check.fails("BPE tokenize_batch expects a text array", function() norm_bpe:tokenize_batch("Hello") end)
check.fails("WordPiece tokenize_batch texts must be strings", function() norm_wp:tokenize_batch({ 1 }) end)

do
    local directory = temporary_directory()
    local vocab = sm.json.decode(read_file(bpe_dir .. "/vocab.json"))
    local merges = {}
    for line in read_file(bpe_dir .. "/merges.txt"):gmatch("[^\r\n]+") do
        if line:sub(1, 8) ~= "#version" then merges[#merges + 1] = line end
    end
    local config_object = sm.json.decode(read_file(bpe_dir .. "/tokenizer_config.json"))
    local added = {}
    for id, spec in pairs(config_object.added_tokens_decoder) do
        added[#added + 1] = {
            id = tonumber(id), content = spec.content, special = spec.special,
            normalized = spec.normalized, lstrip = spec.lstrip, rstrip = spec.rstrip,
            single_word = spec.single_word,
        }
    end
    table.sort(added, function(left, right) return left.id < right.id end)
    local document = {
        version = "1.0",
        model = { type = "BPE", unk_token = "<|endoftext|>", byte_fallback = false,
            ignore_merges = false, fuse_unk = false, vocab = vocab, merges = merges },
        normalizer = sm.json.null,
        pre_tokenizer = { type = "ByteLevel", add_prefix_space = false, trim_offsets = true, use_regex = true },
        decoder = { type = "ByteLevel", add_prefix_space = false, trim_offsets = true, use_regex = true },
        post_processor = { type = "TemplateProcessing", special_tokens = {},
            single = { { Sequence = { id = "A", type_id = 0 } } },
            pair = { { Sequence = { id = "A", type_id = 0 } }, { Sequence = { id = "B", type_id = 1 } } } },
        added_tokens = added,
    }
    write_file(directory .. "/tokenizer.json", sm.json.encode(document))
    write_file(directory .. "/tokenizer_config.json", read_file(bpe_dir .. "/tokenizer_config.json"))
    write_file(directory .. "/special_tokens_map.json", read_file(bpe_dir .. "/special_tokens_map.json"))
    local json_tokenizer = T.from_pretrained(directory)
    assert(json_tokenizer:vocab_size() == file_bpe:vocab_size())
    for _, case in ipairs(fixtures.bpe) do
        list_equal(json_tokenizer:tokenize(case.text), case.tokens, "tokenizer.json BPE tokens " .. case.text)
        list_equal(json_tokenizer:encode(case.text, { add_special_tokens = false }),
            file_bpe:encode(case.text, { add_special_tokens = false }), "tokenizer.json BPE ids " .. case.text)
        assert(json_tokenizer:decode(json_tokenizer:encode(case.text), { skip_special_tokens = true }) == case.skip)
        assert(json_tokenizer:decode(json_tokenizer:encode(case.text), { skip_special_tokens = false }) == case.all)
    end
    assert(json_tokenizer:decode(json_tokenizer:encode("a XTOK b", { add_special_tokens = false }))
        == file_bpe:decode(file_bpe:encode("a XTOK b", { add_special_tokens = false })))

    local only_json = temporary_directory()
    write_file(only_json .. "/tokenizer.json", sm.json.encode(document))
    local auto = T.from_pretrained(only_json)
    list_equal(auto:encode("hello world", { add_special_tokens = false }),
        file_bpe:encode("hello world", { add_special_tokens = false }), "tokenizer.json automatic BPE")
    assert(T.from_pretrained(only_json, { kind = "bpe" }):vocab_size() == file_bpe:vocab_size())

    local function write_variant(name, mutate)
        local variant = temporary_directory()
        local copy = sm.json.decode(sm.json.encode(document))
        mutate(copy)
        write_file(variant .. "/tokenizer.json", sm.json.encode(copy))
        local ok, message = pcall(T.from_pretrained, variant)
        remove_directory(variant)
        assert(not ok and tostring(message):find(name, 1, true), tostring(message))
        return variant
    end
    write_variant("model type must be BPE or WordPiece", function(doc) doc.model.type = "Unigram" end)
    write_variant("NFC normalizer is not supported", function(doc) doc.normalizer = { type = "NFC" } end)
    write_variant("post_processor special token templates are not supported", function(doc)
        doc.post_processor.special_tokens = { cls = { id = "cls", ids = { 1 }, tokens = { "[CLS]" } } }
    end)
    write_variant("added token IDs must be dense", function(doc)
        doc.added_tokens[#doc.added_tokens].id = doc.added_tokens[#doc.added_tokens].id + 3
    end)
    write_variant("BPE dropout is not supported", function(doc) doc.model.dropout = { p = 0.1 } end)
    write_variant("BPE dropout is not supported", function(doc) doc.model.dropout = 0.1 end)
    write_variant("model.unk_token must name a token in model.vocab", function(doc)
        doc.model.unk_token = "<missing>"
    end)
    write_variant("tokenizer.json padding is not supported", function(doc) doc.padding = {} end)
    write_variant("tokenizer.json truncation is not supported", function(doc) doc.truncation = {} end)

    local lower = temporary_directory()
    local lower_doc = {
        model = { type = "BPE", vocab = { a = 0, b = 1, ab = 2, ["<|endoftext|>"] = 3 },
            merges = { "a b" }, unk_token = sm.json.null, dropout = 0 },
        padding = sm.json.null,
        truncation = sm.json.null,
        normalizer = { type = "Lowercase" },
        pre_tokenizer = { type = "ByteLevel", add_prefix_space = false, use_regex = true },
        decoder = { type = "ByteLevel" },
        added_tokens = sm.json.decode("[]"),
    }
    write_file(lower .. "/tokenizer.json", sm.json.encode(lower_doc))
    local lower_tokenizer = T.from_pretrained(lower)
    list_equal(lower_tokenizer:tokenize("AB"), { "ab" }, "tokenizer.json Lowercase normalizer")
    check.fails("unk_token is missing", function() lower_tokenizer:encode("q") end)
    remove_directory(lower)
    remove_directory(only_json)
    remove_directory(directory)
end

do
    local json_wp_dir = temporary_directory()
    local wp_vocab = {}
    local wp_lines = {}
    for line in read_file(wordpiece_dir .. "/vocab.txt"):gmatch("[^\r\n]+") do
        wp_lines[#wp_lines + 1] = line
    end
    for index, token in ipairs(wp_lines) do wp_vocab[token] = index - 1 end
    local wp_added = sm.json.decode("[]")
    wp_added[#wp_added + 1] = {
        id = 15, content = "FOOTOK", single_word = false, lstrip = false, rstrip = false,
        normalized = true, special = false,
    }
    wp_added[#wp_added + 1] = {
        id = 16, content = "<extra>", single_word = false, lstrip = false, rstrip = false,
        normalized = false, special = true,
    }
    local function template_items(spec)
        local items = sm.json.decode("[]")
        for index, item in ipairs(spec) do
            if item == "A" or item == "B" then
                items[index] = { Sequence = { id = item, type_id = 0 } }
            else
                items[index] = { SpecialToken = { id = item, type_id = 0 } }
            end
        end
        return items
    end
    local wp_post = {
        type = "TemplateProcessing",
        single = template_items({ "[CLS]", "A", "[SEP]" }),
        pair = template_items({ "[CLS]", "A", "[SEP]", "B", "[SEP]" }),
        special_tokens = {
            ["[CLS]"] = { id = "[CLS]", ids = { 2 }, tokens = { "[CLS]" } },
            ["[SEP]"] = { id = "[SEP]", ids = { 3 }, tokens = { "[SEP]" } },
        },
    }
    local wp_doc = {
        version = "1.0",
        model = { type = "WordPiece", unk_token = "[UNK]", continuing_subword_prefix = "##",
            max_input_chars_per_word = 100, vocab = wp_vocab },
        normalizer = { type = "BertNormalizer", clean_text = true, handle_chinese_chars = true,
            lowercase = true, strip_accents = sm.json.null },
        pre_tokenizer = { type = "BertPreTokenizer" },
        decoder = { type = "WordPiece", prefix = "##", cleanup = true },
        post_processor = wp_post,
        added_tokens = wp_added,
    }
    write_file(json_wp_dir .. "/tokenizer.json", sm.json.encode(wp_doc))
    write_file(json_wp_dir .. "/tokenizer_config.json", read_file(wordpiece_dir .. "/tokenizer_config.json"))
    write_file(json_wp_dir .. "/special_tokens_map.json", read_file(wordpiece_dir .. "/special_tokens_map.json"))
    write_file(json_wp_dir .. "/added_tokens.json", read_file(wordpiece_dir .. "/added_tokens.json"))
    local json_wp = T.from_pretrained(json_wp_dir)
    assert(json_wp._kind == "WordPiece" and json_wp:vocab_size() == wordpiece_file:vocab_size())
    assert(#json_wp:state_dict().added_tokens == #wordpiece_file:state_dict().added_tokens)
    for _, case in ipairs(fixtures.wordpiece) do
        list_equal(json_wp:tokenize(case.text), wordpiece_file:tokenize(case.text),
            "tokenizer.json WordPiece tokens " .. case.text)
        list_equal(json_wp:encode(case.text, { add_special_tokens = false }),
            wordpiece_file:encode(case.text, { add_special_tokens = false }),
            "tokenizer.json WordPiece ids " .. case.text)
        list_equal(json_wp:encode(case.text), wordpiece_file:encode(case.text),
            "tokenizer.json WordPiece special ids " .. case.text)
        assert(json_wp:decode(json_wp:encode(case.text), { skip_special_tokens = true }) == case.skip)
        assert(json_wp:decode(json_wp:encode(case.text), { skip_special_tokens = false }) == case.all)
    end
    assert(json_wp:normalize("  Hello\tWORLD  ") == wordpiece_file:normalize("  Hello\tWORLD  "))
    assert(json_wp:normalize("你好") == wordpiece_file:normalize("你好"))
    list_equal(json_wp:encode("Hello FOOTOK <extra>", { add_special_tokens = false }),
        wordpiece_file:encode("Hello FOOTOK <extra>", { add_special_tokens = false }),
        "tokenizer.json WordPiece added tokens")
    local wp_state_copy = T.WordPiece(json_wp:state_dict())
    list_equal(wp_state_copy:encode("Hello FOOTOK <extra>"),
        json_wp:encode("Hello FOOTOK <extra>"), "tokenizer.json WordPiece state round trip")

    -- Only tokenizer.json, explicit kind, and honest rejection of wrong explicit kind.
    local wp_only = temporary_directory()
    write_file(wp_only .. "/tokenizer.json", sm.json.encode(wp_doc))
    local wp_auto = T.from_pretrained(wp_only)
    assert(wp_auto._kind == "WordPiece" and wp_auto:vocab_size() == 17)
    list_equal(wp_auto:encode("Hello world"), json_wp:encode("Hello world"),
        "tokenizer.json WordPiece auto detection")
    local wp_explicit = T.from_pretrained(wp_only, { kind = "wordpiece" })
    list_equal(wp_explicit:encode("Hello world"), json_wp:encode("Hello world"),
        "tokenizer.json WordPiece kind=wordpiece")
    check.fails("tokenizer.json model type must be BPE", function()
        T.from_pretrained(wp_only, { kind = "bpe" })
    end)

    local function wp_variant(label_text, mutate)
        local variant = temporary_directory()
        local copy = sm.json.decode(sm.json.encode(wp_doc))
        mutate(copy)
        write_file(variant .. "/tokenizer.json", sm.json.encode(copy))
        local ok, message = pcall(T.from_pretrained, variant)
        remove_directory(variant)
        assert(not ok and tostring(message):find(label_text, 1, true), tostring(message))
    end
    wp_variant("BertNormalizer clean_text=false is not supported", function(doc)
        doc.normalizer.clean_text = false
    end)
    wp_variant("NFC normalizer is not supported", function(doc) doc.normalizer = { type = "NFC" } end)
    wp_variant("normalizer type is not supported", function(doc) doc.normalizer = { type = "Mystery" } end)
    wp_variant("pre_tokenizer type is not supported", function(doc)
        doc.pre_tokenizer = { type = "Whitespace" }
    end)
    wp_variant("decoder cleanup=false is not supported", function(doc) doc.decoder.cleanup = false end)
    wp_variant("continuing_subword_prefix is not supported", function(doc)
        doc.model.continuing_subword_prefix = "@@"
    end)
    wp_variant("max_input_chars_per_word must be a positive exact integer", function(doc)
        doc.model.max_input_chars_per_word = 0
    end)
    wp_variant("WordPiece post_processor template is not supported", function(doc)
        doc.post_processor.single = template_items({ "A" })
    end)
    wp_variant("post_processor special token ID mismatch", function(doc)
        doc.post_processor.special_tokens["[CLS]"].ids = { 1 }
    end)
    wp_variant("post_processor template references unknown special token", function(doc)
        doc.post_processor.single[1].SpecialToken.id = "MISSING"
    end)

    local cased = temporary_directory()
    local cased_doc = sm.json.decode(sm.json.encode(wp_doc))
    cased_doc.normalizer.lowercase = false
    cased_doc.normalizer.strip_accents = false
    write_file(cased .. "/tokenizer.json", sm.json.encode(cased_doc))
    local cased_tokenizer = T.from_pretrained(cased)
    list_equal(cased_tokenizer:tokenize("Hello"), { "[UNK]" }, "tokenizer.json WordPiece cased normalizer")
    list_equal(cased_tokenizer:tokenize("hello"), { "hello" }, "tokenizer.json WordPiece cased token")
    remove_directory(cased)

    local no_post = temporary_directory()
    local no_post_doc = sm.json.decode(sm.json.encode(wp_doc))
    no_post_doc.post_processor = sm.json.null
    write_file(no_post .. "/tokenizer.json", sm.json.encode(no_post_doc))
    local no_post_tokenizer = T.from_pretrained(no_post)
    list_equal(no_post_tokenizer:encode("Hello"), json_wp:encode("Hello"),
        "tokenizer.json WordPiece null post_processor")
    remove_directory(no_post)

    remove_directory(wp_only)
    remove_directory(json_wp_dir)
end

print(("PASS %s BPE/WordPiece tokenizers, file loading, training, special/added tokens, batch encoding, tensor IDs, batch lengths/special-token masks, normalize, state, checkpoints, and validation"):format(batch_device))
