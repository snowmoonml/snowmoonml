-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Reference token strings, IDs, and BPE decode strings were generated with
-- HuggingFace tokenizers 1.0.0 from the adjacent fixture directories.
-- IDs are zero-based to match the reference library; Snowmoon adds one.
return {
  bpe = {
    { text = "foobar", tokens = { "foobar" }, ids0 = { 261 }, skip = "foobar", all = "foobar" },
    { text = "a foobar b", tokens = { "a", "\196\160", "foobar", "\196\160", "b" }, ids0 = { 97, 32, 261, 32, 98 }, skip = "a foobar b", all = "a foobar b" },
    { text = "fooxbar", tokens = { "f", "o", "o", "x", "b", "a", "r" }, ids0 = { 102, 111, 111, 120, 98, 97, 114 }, skip = "fooxbar", all = "fooxbar" },
    { text = " XTOK world", tokens = { "XTOK", "\196\160", "w", "o", "r", "l", "d" }, ids0 = { 262, 32, 119, 111, 114, 108, 100 }, skip = "XTOK world", all = "XTOK world" },
    { text = "a XTOK b", tokens = { "a", "XTOK", "\196\160", "b" }, ids0 = { 97, 262, 32, 98 }, skip = "aXTOK b", all = "aXTOK b" },
    { text = "  XTOK  ", tokens = { "XTOK", "\196\160", "\196\160" }, ids0 = { 262, 32, 32 }, skip = "XTOK  ", all = "XTOK  " },
    { text = "YTOK   next", tokens = { "YTOK", "n", "e", "x", "t" }, ids0 = { 263, 110, 101, 120, 116 }, skip = "YTOKnext", all = "YTOKnext" },
    { text = "XTOK YTOK", tokens = { "XTOK", "\196\160", "YTOK" }, ids0 = { 262, 32, 263 }, skip = "XTOK YTOK", all = "XTOK YTOK" },
    { text = "qzw", tokens = { "qzw" }, ids0 = { 264 }, skip = "qzw", all = "qzw" },
    { text = "aqzw", tokens = { "a", "q", "z", "w" }, ids0 = { 97, 113, 122, 119 }, skip = "aqzw", all = "aqzw" },
    { text = "qzw-b", tokens = { "qzw", "-", "b" }, ids0 = { 264, 45, 98 }, skip = "qzw-b", all = "qzw-b" },
    { text = "a qzw b", tokens = { "a", "\196\160", "qzw", "\196\160", "b" }, ids0 = { 97, 32, 264, 32, 98 }, skip = "a qzw b", all = "a qzw b" },
    { text = "<extra> hello", tokens = { "<extra>", "\196\160", "he", "l", "l", "o" }, ids0 = { 265, 32, 259, 108, 108, 111 }, skip = " hello", all = "<extra> hello" },
    { text = "Hello world", tokens = { "H", "e", "l", "l", "o", "\196\160", "w", "o", "r", "l", "d" }, ids0 = { 72, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100 }, skip = "Hello world", all = "Hello world" },
    { text = "  spaces   and\ttabs", tokens = { "\196\160", "\196\160", "s", "p", "a", "c", "e", "s", "\196\160", "\196\160", "\196\160", "a", "n", "d", "\196\137", "t", "a", "b", "s" }, ids0 = { 32, 32, 115, 112, 97, 99, 101, 115, 32, 32, 32, 97, 110, 100, 9, 116, 97, 98, 115 }, skip = "  spaces   and\ttabs", all = "  spaces   and\ttabs" },
    { text = "  the he  ", tokens = { "\196\160", "\196\160the", "\196\160", "he", "\196\160", "\196\160" }, ids0 = { 32, 258, 32, 259, 32, 32 }, skip = "  the he  ", all = "  the he  " },
    { text = "<|endoftext|>hi", tokens = { "<|endoftext|>", "h", "i" }, ids0 = { 260, 104, 105 }, skip = "hi", all = "<|endoftext|>hi" },
  },
  bpe_prefix_space = {
    { text = "Hello world", ids0 = { 32, 72, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100 } },
    { text = " hello", ids0 = { 32, 259, 108, 108, 111 } },
    { text = "the he", ids0 = { 258, 32, 259 } },
  },
  wordpiece = {
    { text = "Hello, unaffable world!", ids0 = { 5, 12, 7, 8, 9, 6, 11 }, with_special_ids0 = { 2, 5, 12, 7, 8, 9, 6, 11, 3 }, skip = "hello , unaffable world !", all = "[CLS] hello , unaffable world ! [SEP]" },
    { text = "FOOTOK footok FooTok", ids0 = { 15, 15, 15 }, with_special_ids0 = { 2, 15, 15, 15, 3 }, skip = "FOOTOK FOOTOK FOOTOK", all = "[CLS] FOOTOK FOOTOK FOOTOK [SEP]" },
    { text = "<extra> Hello", ids0 = { 16, 5 }, with_special_ids0 = { 2, 16, 5, 3 }, skip = "hello", all = "[CLS] <extra> hello [SEP]" },
    { text = "unaffable playing", ids0 = { 7, 8, 9, 1 }, with_special_ids0 = { 2, 7, 8, 9, 1, 3 }, skip = "unaffable", all = "[CLS] unaffable [UNK] [SEP]" },
    { text = "caf\195\169", ids0 = { 10 }, with_special_ids0 = { 2, 10, 3 }, skip = "cafe", all = "[CLS] cafe [SEP]" },
    { text = "  spaces   and\ttabs", ids0 = { 1, 1, 1 }, with_special_ids0 = { 2, 1, 1, 1, 3 }, skip = "", all = "[CLS] [UNK] [UNK] [UNK] [SEP]" },
    { text = "\228\189\160\229\165\189", ids0 = { 1, 1 }, with_special_ids0 = { 2, 1, 1, 3 }, skip = "", all = "[CLS] [UNK] [UNK] [SEP]" },
  },
}
