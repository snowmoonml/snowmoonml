-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- NumPy references implementing scikit-learn 1.5.2 calibration_curve
-- uniform/quantile binning (searchsorted left boundaries, linear
-- percentile interpolation, nonempty bins only).
return {
    cases = {
    { name = "sklearn_doc_uniform", probabilities = { 0.1, 0.2, 0.3, 0.4, 0.65, 0.7, 0.8, 0.9, 1.0 }, labels = { 1, 1, 1, 1, 2, 2, 2, 2, 2 }, options = { n_bins = 3, strategy = "uniform", from_logits = false }, expected = { prob_true = { 0.0, 0.5, 1.0 }, prob_pred = { 0.20000000000000004, 0.525, 0.85 } } },
    { name = "sklearn_doc_quantile", probabilities = { 0.1, 0.2, 0.3, 0.4, 0.65, 0.7, 0.8, 0.9, 1.0 }, labels = { 1, 1, 1, 1, 2, 2, 2, 2, 2 }, options = { n_bins = 3, strategy = "quantile", from_logits = false }, expected = { prob_true = { 0.0, 0.6666666666666666, 1.0 }, prob_pred = { 0.20000000000000004, 0.5833333333333334, 0.9 } } },
    { name = "boundary_uniform", probabilities = { 0.0, 0.25, 0.25, 0.5, 1.0, 0.75 }, labels = { 2, 1, 2, 2, 1, 2 }, options = { n_bins = 2, strategy = "uniform", from_logits = false }, expected = { prob_true = { 0.75, 0.5 }, prob_pred = { 0.25, 0.875 } } },
    { name = "quantile_small", probabilities = { 0.05, 0.2, 0.25, 0.4, 0.55, 0.6, 0.8, 0.95 }, labels = { 1, 1, 2, 2, 1, 2, 2, 2 }, options = { n_bins = 4, strategy = "quantile", from_logits = false }, expected = { prob_true = { 0.0, 1.0, 0.5, 1.0 }, prob_pred = { 0.125, 0.325, 0.575, 0.875 } } },
    { name = "positive_label_one", probabilities = { 0.15, 0.35, 0.55, 0.85 }, labels = { 1, 2, 1, 2 }, options = { n_bins = 2, strategy = "uniform", from_logits = false, positive_label = 1 }, expected = { prob_true = { 0.5, 0.5 }, prob_pred = { 0.25, 0.7 } } },
},
}
