-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- NumPy references implementing scikit-learn 1.5.2 roc_curve/
-- precision_recall_curve exact threshold sweep semantics (one-based labels),
-- anchored by documented scikit-learn and TorchMetrics examples.
return {
    roc_cases = {
    { name = "sklearn_roc_doc", scores = { 0.1, 0.4, 0.35, 0.8 }, labels = { 1, 1, 2, 2 }, options = { positive_label = 2 }, expected = { false_positive_rate = { 0.0, 0.0, 0.5, 0.5, 1.0 }, true_positive_rate = { 0.0, 0.5, 0.5, 1.0, 1.0 }, thresholds = { math.huge, 0.8, 0.4, 0.35, 0.1 } } },
    { name = "torchmetrics_roc_doc", scores = { 0.0, 0.5, 0.7, 0.8 }, labels = { 1, 2, 2, 1 }, options = {  }, expected = { false_positive_rate = { 0.0, 0.5, 0.5, 1.0 }, true_positive_rate = { 0.0, 0.0, 1.0, 1.0 }, thresholds = { math.huge, 0.8, 0.5, 0.0 } } },
    { name = "drop_intermediate_true", scores = { 0.9, 0.8, 0.7, 0.6, 0.5, 0.4 }, labels = { 2, 1, 1, 2, 1, 2 }, options = { drop_intermediate = true }, expected = { false_positive_rate = { 0.0, 0.0, 0.6666666666666666, 0.6666666666666666, 1.0, 1.0 }, true_positive_rate = { 0.0, 0.3333333333333333, 0.3333333333333333, 0.6666666666666666, 0.6666666666666666, 1.0 }, thresholds = { math.huge, 0.9, 0.7, 0.6, 0.5, 0.4 } } },
    { name = "drop_intermediate_false", scores = { 0.9, 0.8, 0.7, 0.6, 0.5, 0.4 }, labels = { 2, 1, 1, 2, 1, 2 }, options = { drop_intermediate = false }, expected = { false_positive_rate = { 0.0, 0.0, 0.3333333333333333, 0.6666666666666666, 0.6666666666666666, 1.0, 1.0 }, true_positive_rate = { 0.0, 0.3333333333333333, 0.3333333333333333, 0.3333333333333333, 0.6666666666666666, 0.6666666666666666, 1.0 }, thresholds = { math.huge, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4 } } },
    { name = "tie_and_negative_only", scores = { 0.5, 0.5, 0.5, 0.2 }, labels = { 1, 1, 1, 1 }, options = {  }, expected = { false_positive_rate = { 0.0, 0.75, 1.0 }, true_positive_rate = { 0.0, 0.0, 0.0 }, thresholds = { math.huge, 0.5, 0.2 } } },
    { name = "positive_only", scores = { 0.2, 0.7, 0.7 }, labels = { 2, 2, 2 }, options = {  }, expected = { false_positive_rate = { 0.0, 0.0, 0.0 }, true_positive_rate = { 0.0, 0.6666666666666666, 1.0 }, thresholds = { math.huge, 0.7, 0.2 } } },
},
    pr_cases = {
    { name = "sklearn_pr_doc", scores = { 0.1, 0.4, 0.35, 0.8 }, labels = { 1, 1, 2, 2 }, options = { positive_label = 2 }, expected = { precision = { 0.5, 0.6666666666666666, 0.5, 1.0, 1.0 }, recall = { 1.0, 1.0, 0.5, 0.5, 0.0 }, thresholds = { 0.1, 0.35, 0.4, 0.8 } } },
    { name = "torchmetrics_pr_doc", scores = { 0.0, 0.5, 0.7, 0.8 }, labels = { 1, 2, 2, 1 }, options = {  }, expected = { precision = { 0.5, 0.6666666666666666, 0.5, 0.0, 1.0 }, recall = { 1.0, 1.0, 0.5, 0.0, 0.0 }, thresholds = { 0.0, 0.5, 0.7, 0.8 } } },
    { name = "drop_intermediate_true", scores = { 0.9, 0.8, 0.7, 0.6, 0.5, 0.4 }, labels = { 2, 1, 1, 2, 1, 2 }, options = { drop_intermediate = true }, expected = { precision = { 0.5, 0.4, 0.5, 0.3333333333333333, 1.0, 1.0 }, recall = { 1.0, 0.6666666666666666, 0.6666666666666666, 0.3333333333333333, 0.3333333333333333, 0.0 }, thresholds = { 0.4, 0.5, 0.6, 0.7, 0.9 } } },
    { name = "drop_intermediate_false", scores = { 0.9, 0.8, 0.7, 0.6, 0.5, 0.4 }, labels = { 2, 1, 1, 2, 1, 2 }, options = { drop_intermediate = false }, expected = { precision = { 0.5, 0.4, 0.5, 0.3333333333333333, 0.5, 1.0, 1.0 }, recall = { 1.0, 0.6666666666666666, 0.6666666666666666, 0.3333333333333333, 0.3333333333333333, 0.3333333333333333, 0.0 }, thresholds = { 0.4, 0.5, 0.6, 0.7, 0.8, 0.9 } } },
    { name = "no_positive", scores = { 0.9, 0.8, 0.7 }, labels = { 1, 1, 1 }, options = {  }, expected = { precision = { 0.0, 0.0, 0.0, 1.0 }, recall = { 1.0, 1.0, 1.0, 0.0 }, thresholds = { 0.7, 0.8, 0.9 } } },
},
    multiclass = { scores = {
    0.7,
    0.2,
    0.1,
    0.45,
    0.32,
    0.23,
    0.12,
    0.73,
    0.15,
    0.21,
    0.34,
    0.45,
    0.36,
    0.42,
    0.22,
    0.05,
    0.16,
    0.79,
}, labels = { 1, 1, 2, 2, 3, 3 }, num_classes = 3, roc = {
    { false_positive_rate = { 0.0, 0.0, 0.0, 1.0 }, true_positive_rate = { 0.0, 0.5, 1.0, 1.0 }, thresholds = { math.huge, 0.7, 0.45, 0.05 } },
    { false_positive_rate = { 0.0, 0.0, 0.25, 0.25, 1.0 }, true_positive_rate = { 0.0, 0.5, 0.5, 1.0, 1.0 }, thresholds = { math.huge, 0.73, 0.42, 0.34, 0.16 } },
    { false_positive_rate = { 0.0, 0.0, 0.5, 0.5, 1.0 }, true_positive_rate = { 0.0, 0.5, 0.5, 1.0, 1.0 }, thresholds = { math.huge, 0.79, 0.23, 0.22, 0.1 } },
}, pr = {
    { precision = { 0.3333333333333333, 0.4, 0.5, 0.6666666666666666, 1.0, 1.0, 1.0 }, recall = { 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0 }, thresholds = { 0.05, 0.12, 0.21, 0.36, 0.45, 0.7 } },
    { precision = { 0.3333333333333333, 0.4, 0.5, 0.6666666666666666, 0.5, 1.0, 1.0 }, recall = { 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.0 }, thresholds = { 0.16, 0.2, 0.32, 0.34, 0.42, 0.73 } },
    { precision = { 0.3333333333333333, 0.4, 0.5, 0.3333333333333333, 0.5, 1.0, 1.0 }, recall = { 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.0 }, thresholds = { 0.1, 0.15, 0.22, 0.23, 0.45, 0.79 } },
} },
}
