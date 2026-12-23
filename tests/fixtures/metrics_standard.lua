-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- NumPy references implementing scikit-learn 1.5.2 balanced_accuracy_score/
-- matthews_corrcoef formulas and TorchMetrics 1.4.0 multiclass/binary
-- top-label calibration error double-precision binning.
return {
    balanced_cases = {
    { name = "binary_doc", labels = { 1, 2, 1, 1, 2, 1 }, predictions = { 1, 2, 1, 1, 1, 2 }, expected = 0.625, adjusted_expected = 0.25 },
    { name = "multiclass", labels = { 1, 2, 3, 1, 2, 3, 2 }, predictions = { 1, 3, 2, 1, 2, 1, 2 }, expected = 0.5555555555555555, adjusted_expected = 0.3333333333333332 },
},
    mcc_cases = {
    { name = "sklearn_binary_doc", labels = { 2, 2, 2, 1 }, predictions = { 2, 1, 2, 2 }, expected = -0.3333333333333333 },
    { name = "torchmetrics_binary_doc", labels = { 2, 2, 1, 1 }, predictions = { 1, 2, 1, 1 }, expected = 0.5773502691896258 },
    { name = "torchmetrics_multiclass_doc", labels = { 3, 2, 1, 1 }, predictions = { 3, 2, 1, 2 }, expected = 0.7 },
    { name = "perfect", labels = { 1, 2, 3, 2, 1 }, predictions = { 1, 2, 3, 2, 1 }, expected = 1.0 },
    { name = "inverse", labels = { 1, 1, 2, 2 }, predictions = { 2, 2, 1, 1 }, expected = -1.0 },
    { name = "degenerate", labels = { 1, 1, 1 }, predictions = { 1, 1, 1 }, expected = 0.0 },
},
    calibration_cases = {
    { name = "binary_example", scores = { 0.25, 0.25, 0.55, 0.75, 0.75 }, labels = { 1, 1, 2, 2, 2 }, shape = { 5 }, options = { n_bins = 2, from_logits = false }, expected = { l1 = 0.29000000000000004, l2 = 0.2918332857414772, max = 0.31666666666666676 } },
    { name = "multiclass_example", scores = {
    0.25,
    0.2,
    0.55,
    0.55,
    0.05,
    0.4,
    0.1,
    0.3,
    0.6,
    0.9,
    0.05,
    0.05,
}, labels = { 1, 2, 3, 1 }, shape = { 4, 3 }, options = { num_classes = 3, n_bins = 3, from_logits = false }, expected = { l1 = 0.2000000000000001, l2 = 0.20816659994661338, max = 0.23333333333333345 } },
},
}
