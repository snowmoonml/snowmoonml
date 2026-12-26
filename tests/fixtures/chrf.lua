-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Values from SacreBLEU test/test_chrf.py (CHRF / corpus_chrf / sentence_chrf).
return {
    eps_cases = {
        { hypotheses = { "abcdefg" }, references = { "hijklmnop" }, expected = 0.0 },
        { hypotheses = { "a" }, references = { "b" }, expected = 0.0 },
        { hypotheses = { "" }, references = { "b" }, expected = 0.0 },
        { hypotheses = { "" }, references = { "reference" }, expected = 0.0 },
        { hypotheses = { "aa" }, references = { "ab" }, expected = 8.3333 },
        { hypotheses = { "a", "b" }, references = { "a", "c" }, expected = 8.3333 },
        { hypotheses = { "a" }, references = { "a" }, expected = 16.6667 },
        { hypotheses = { "a b c" }, references = { "a b c" }, expected = 50.0 },
        { hypotheses = { "a b c" }, references = { "abc" }, expected = 50.0 },
        { hypotheses = { " risk assessment must be made of those who are qualified and expertise in the sector - these are the scientists ." },
          references = { "risk assessment has to be undertaken by those who are qualified and expert in that area - that is the scientists ." },
          expected = 63.361730 },
        { hypotheses = { " Die    Beziehung zwischen  Obama und Netanjahu ist nicht gerade  freundlich. " },
          references = { "Das Verhältnis zwischen Obama und Netanyahu ist nicht gerade freundschaftlich." },
          expected = 64.1302698 },
        { hypotheses = { "Niemand hat die Absicht, eine Mauer zu errichten" },
          references = { "Niemand hat die Absicht, eine Mauer zu errichten" }, expected = 100.0 },
    },
    effective_cases = {
        { hypotheses = { "a" }, references = { "a" }, expected = 100.0 },
        { hypotheses = { "" }, references = { "reference" }, expected = 0.0 },
        { hypotheses = { "a b c" }, references = { "a b c" }, expected = 100.0 },
        { hypotheses = { "a b c" }, references = { "abc" }, expected = 100.0 },
        { hypotheses = { "" }, references = { "c" }, expected = 0.0 },
        { hypotheses = { "a", "b" }, references = { "a", "c" }, expected = 50.0 },
        { hypotheses = { "aa" }, references = { "ab" }, expected = 25.0 },
    },
    whitespace_cases = {
        { hypotheses = { "Die Beziehung zwischen Obama und Netanjahu ist nicht gerade freundlich." },
          references = { "Das Verhältnis zwischen Obama und Netanyahu ist nicht gerade freundschaftlich." },
          expected = 67.3481606 },
        { hypotheses = { "risk assessment must be made of those who are qualified and expertise in the sector - these are the scientists ." },
          references = { "risk assessment has to be undertaken by those who are qualified and expert in that area - that is the scientists ." },
          expected = 65.2414427 },
    },
    sentence_cases = {
        { hypothesis = "Co nás nejvíc trápí, protože lékaři si vybírají, kdo bude žít a kdo zemře.",
          references = { "Nejvíce smutní jsme z toho, že musíme rozhodovat o tom, kdo bude žít a kdo zemře." },
          expected = 39.14078509 },
        { hypothesis = "Nebo prostě nemají vybavení, které by jim pomohlo, uvedli lékaři.",
          references = { "A někdy nemáme ani potřebný materiál, abychom jim pomohli, popsali lékaři." },
          expected = 31.22557079 },
        { hypothesis = "Lapali po dechu, jejich životy skončily dřív, než skutečně začaly.",
          references = { "Lapali po dechu a pak jejich život skončil - dřív, než skutečně mohl začít, připomněli." },
          expected = 57.15704367 },
    },
}
