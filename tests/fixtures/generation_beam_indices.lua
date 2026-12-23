-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Independent Python reference implementing Snowmoon beam search and
-- beam-source histories for deterministic_logits forwards.
return {
    cases = {
    { name = "beam_switch", prompt = {
    { 1, 2 },
}, vocab = 5, options = { num_beams = 3, num_return_sequences = 2, max_new_tokens = 4, length_penalty = 0.8, early_stopping = false, eos_token_id = 5, pad_token_id = 1, output_beam_indices = true }, sequences = {
    { 1, 2, 5, 1, 1, 1 },
    { 1, 2, 3, 4, 3, 2 },
}, sequences_scores = { -0.47160623314261746, -0.9120351686659026 }, beam_indices = {
    { 0, 0, 1, 0, 0, 0 },
    { 0, 0, 1, 2, 3, 1 },
} },
    { name = "beam_batch", prompt = {
    { 1, 2 },
    { 3, 4 },
}, vocab = 5, options = { num_beams = 2, num_return_sequences = 2, max_new_tokens = 3, eos_token_id = 5, pad_token_id = 1, output_beam_indices = true }, sequences = {
    { 1, 2, 5, 1, 1 },
    { 1, 2, 4, 4, 4 },
    { 3, 4, 2, 5, 1 },
    { 3, 4, 2, 4, 4 },
}, sequences_scores = { -0.4105570719162689, -0.6923195405587078, -0.4416985400135786, -0.524047000415749 }, beam_indices = {
    { 0, 0, 1, 0, 0 },
    { 0, 0, 1, 1, 1 },
    { 0, 0, 3, 3, 0 },
    { 0, 0, 3, 3, 3 },
} },
    { name = "beam_no_eos", prompt = {
    { 2, 1 },
}, vocab = 4, options = { num_beams = 2, num_return_sequences = 1, max_new_tokens = 3, pad_token_id = 1, output_beam_indices = true }, sequences = {
    { 2, 1, 4, 4, 4 },
}, sequences_scores = { -0.45937836125646514 }, beam_indices = {
    { 0, 0, 1, 1, 1 },
} },
    { name = "beam_early", prompt = {
    { 1, 2, 3 },
}, vocab = 5, options = { num_beams = 3, num_return_sequences = 1, max_new_tokens = 5, early_stopping = true, eos_token_id = 2, pad_token_id = 1, output_beam_indices = true }, sequences = {
    { 1, 2, 3, 4, 3, 2 },
}, sequences_scores = { -0.390937060401343 }, beam_indices = {
    { 0, 0, 0, 1, 1, 1 },
} },
    { name = "beam_min_len", prompt = {
    { 2, 1 },
}, vocab = 5, options = { num_beams = 2, num_return_sequences = 2, max_new_tokens = 4, early_stopping = "never", eos_token_id = 5, pad_token_id = 1, output_beam_indices = true }, sequences = {
    { 2, 1, 5, 1 },
    { 2, 1, 4, 5 },
}, sequences_scores = { -0.4105571107000559, -0.7221527504789375 }, beam_indices = {
    { 0, 0, 1, 0 },
    { 0, 0, 1, 1 },
} },
},
}
