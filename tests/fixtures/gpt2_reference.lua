-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Independent NumPy GPT-2 reference (transformers 4.30.2 modeling_gpt2.py equations).
-- Synthetic weight values use ((index * 7 + offset) % 19 - 9) / 40 in float32, offset += 3 in key order.
return {
    config = { model_type = "gpt2", vocab_size = 7, n_positions = 8, n_embd = 4, n_layer = 2, n_head = 2, n_inner = 8, layer_norm_epsilon = 1e-5, activation_function = "gelu_new", scale_attn_weights = true, scale_attn_by_inverse_layer_idx = false, tie_word_embeddings = false },
    ids = { 1, 2, 3, 4, 5 },
    expected_logits = { shape = { 1, 5, 7 }, values = { 0.0798293138, -0.04599060313, 0.06977262089, -0.05604729791, 0.05971592246, -0.0002401673508, 0.04965922879, 0.0984952407, -0.05254726776, 0.1015700189, -0.04947249455, 0.1046447875, -0.04456520655, 0.1077195646, 0.08035876343, -0.04647311294, 0.07035065212, -0.05648122614, 0.06034253524, -0.000326666054, 0.05033442318, 0.1314650288, -0.06283457995, 0.1315208675, -0.06277874724, 0.1315766946, -0.0450860847, 0.1316325325, 0.08045812752, -0.04647922545, 0.07045747142, -0.05647988345, 0.06045680973, -0.0003946095883, 0.05045615288 } },
}
