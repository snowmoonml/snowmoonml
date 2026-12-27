-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Independent NumPy float64 reference for EleutherAI/pythia-14m
-- (config sha256 f97f966a..., model.safetensors sha256 116a0253..., transformers 4.40.0).
-- Input token IDs are one-based Snowmoon IDs; positions are zero-based vocabulary columns.

return {
    input_ids = { 1, 4, 9, 16 },
    positions = { 0, 1, 123, 1000, 50000, 50303 },
    row4_values = {
        8.686750411987305, -1.8474746942520142, -5.114715099334717,
        5.296544075012207, 4.28033971786499, -1.8477669954299927,
    },
    top1_score = 13.072196960449219,
}
