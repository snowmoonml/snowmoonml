-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Expected token sets and tokenization samples were generated with
-- HuggingFace tokenizers 0.23.3 WordPieceTrainer using BertNormalizer
-- and BertPreTokenizer. Snowmoon sorts continuation pieces deterministically,
-- so token IDs differ while the vocabulary token set and token output match.
return {
    cases = {
        {
            name = "basic",
            options = { vocab_size = 40, min_frequency = 2, special_tokens = { "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]" } },
            vocab_size = 40,
            vocab = { "##a", "##b", "##d", "##e", "##f", "##g", "##i", "##l", "##n", "##o", "##r", "##s", "##t", "##w", "##y", "[CLS]", "[MASK]", "[PAD]", "[SEP]", "[UNK]", "a", "b", "d", "e", "f", "g", "h", "i", "l", "lo", "low", "n", "o", "p", "r", "s", "t", "u", "w", "y" },
            samples = {
                { text = "lowest unaffable hello", tokens = { "low", "##e", "##s", "##t", "u", "##n", "##a", "##f", "##f", "##a", "##b", "##l", "##e", "h", "##e", "##l", "##l", "##o" } },
                { text = "Hello World", tokens = { "h", "##e", "##l", "##l", "##o", "w", "##o", "##r", "##l", "##d" } },
            },
        },
        {
            name = "min_frequency_one",
            options = { vocab_size = 20, min_frequency = 1, special_tokens = { "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]" } },
            vocab_size = 15,
            vocab = { "##a", "##ab", "##b", "##c", "[CLS]", "[MASK]", "[PAD]", "[SEP]", "[UNK]", "a", "ab", "abab", "ac", "b", "c" },
            samples = {
                { text = "abab ab ac", tokens = { "abab", "ab", "ac" } },
            },
        },
        {
            name = "unicode",
            options = { vocab_size = 50, min_frequency = 1, special_tokens = { "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]" } },
            vocab_size = 50,
            vocab = { "!", "##a", "##d", "##e", "##f", "##fe", "##g", "##i", "##l", "##n", "##o", "##p", "##r", "##t", "##v", "##y", "'", ",", ".", "[CLS]", "[MASK]", "[PAD]", "[SEP]", "[UNK]", "a", "c", "ca", "cafe", "d", "do", "e", "f", "g", "i", "l", "n", "na", "o", "p", "pl", "r", "s", "st", "t", "v", "w", "y", "\226\128\148", "\228\189\160", "\229\165\189" },
            samples = {
                { text = "Caf\195\169 na\195\175ve \228\189\160\229\165\189", tokens = { "cafe", "na", "##i", "##v", "##e", "\228\189\160", "\229\165\189" } },
                { text = "stop\226\128\148playing", tokens = { "st", "##o", "##p", "\226\128\148", "pl", "##a", "##y", "##i", "##n", "##g" } },
            },
        },
        {
            name = "initial_alphabet",
            options = { vocab_size = 30, min_frequency = 2, special_tokens = { "[UNK]" }, sep_token = false, pad_token = false, cls_token = false, mask_token = false, initial_alphabet = { "z", "q" } },
            vocab_size = 27,
            vocab = { "##d", "##e", "##er", "##i", "##l", "##o", "##r", "##s", "##t", "##w", "[UNK]", "d", "e", "h", "i", "l", "lo", "low", "lower", "n", "o", "q", "r", "s", "t", "w", "z" },
            samples = {
                { text = "low hello qz", tokens = { "low", "h", "##e", "##l", "##l", "##o", "[UNK]" } },
            },
        },
        {
            name = "limit_alphabet",
            options = { vocab_size = 15, min_frequency = 2, special_tokens = { "[UNK]" }, sep_token = false, pad_token = false, cls_token = false, mask_token = false, limit_alphabet = 4 },
            vocab_size = 11,
            vocab = { "##a", "##aa", "##b", "##bb", "##c", "##d", "[UNK]", "a", "b", "c", "d" },
            samples = {
                { text = "aaaaa bbbb ccc dd e", tokens = { "a", "##aa", "##aa", "b", "##bb", "##b", "c", "##c", "##c", "d", "##d", "[UNK]" } },
            },
        },
    },
}
