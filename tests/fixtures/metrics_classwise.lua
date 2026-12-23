-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- NumPy references implementing classwise calibration error by applying
-- TorchMetrics 1.4 right-boundary binary calibration binning per class
-- and averaging per-class errors for the macro reduction.
return {
    cases = {
    { name = "three_class_bins3", probabilities = {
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
}, labels = { 1, 2, 3, 1 }, shape = { 4, 3 }, options = { num_classes = 3, n_bins = 3, from_logits = false }, expected = { l1 = { none = { 0.32500000000000007, 0.09999999999999998, 0.15000000000000008 }, macro = 0.19166666666666674 }, l2 = { none = { 0.3618528706532532, 0.09999999999999998, 0.160727512683216 }, macro = 0.20752679444548972 }, max = { none = { 0.55, 0.09999999999999998, 0.1833333333333334 }, macro = 0.27777777777777785 } } },
    { name = "four_class_bins4", probabilities = {
    0.1,
    0.2,
    0.3,
    0.4,
    0.6,
    0.2,
    0.1,
    0.1,
    0.05,
    0.05,
    0.8,
    0.1,
    0.25,
    0.25,
    0.25,
    0.25,
    0.4,
    0.1,
    0.1,
    0.4,
}, labels = { 2, 1, 4, 3, 4 }, shape = { 5, 4 }, options = { num_classes = 4, n_bins = 4, from_logits = false }, expected = { l1 = { none = { 0.24000000000000002, 0.14, 0.29000000000000004, 0.17000000000000007 }, macro = 0.21000000000000002 }, l2 = { none = { 0.27658633371878666, 0.15041608956491323, 0.39019226030253346, 0.25331140255951107 }, macro = 0.2676265215364361 }, max = { none = { 0.4, 0.25, 0.8, 0.4 }, macro = 0.4625 } } },
    { name = "bounds_n2", probabilities = { 0.0, 1.0, 0.5, 0.5, 0.5, 0.5, 1.0, 0.0 }, labels = { 1, 2, 1, 1 }, shape = { 4, 2 }, options = { num_classes = 2, n_bins = 2, from_logits = false }, expected = { l1 = { none = { 0.25, 0.25 }, macro = 0.25 }, l2 = { none = { 0.5, 0.28867513459481287 }, macro = 0.39433756729740643 }, max = { none = { 1.0, 0.3333333333333333 }, macro = 0.6666666666666666 } } },
},
}
