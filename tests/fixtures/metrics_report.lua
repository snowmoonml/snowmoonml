-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Independent Python references implementing scikit-learn 1.5.2
-- classification_report per-class precision/recall/F1/support, accuracy,
-- macro/weighted/micro averages, and labels subset selection.
return {
    cases = {
    { name = "multiclass", options = { num_classes = 3 }, predictions = { 1, 2, 2, 3, 1, 2, 3, 1 }, targets = { 1, 2, 3, 3, 2, 2, 1, 1 }, weights = { 1.0, 2.0, 0.5, 0.0, 1.5, 2.0, 1.0, 0.75 }, expected = { accuracy = 0.6571428571428571, classes = {
    { class_id = 1, precision = 0.5384615384615384, recall = 0.6363636363636364, f1 = 0.5833333333333334, support = 2.75 },
    { class_id = 2, precision = 0.8888888888888888, recall = 0.7272727272727273, f1 = 0.7999999999999999, support = 5.5 },
    { class_id = 3, precision = 0.0, recall = 0.0, f1 = 0.0, support = 0.5 },
}, macro = { precision = 0.47578347578347574, recall = 0.4545454545454546, f1 = 0.4611111111111111 }, weighted = { precision = 0.7279609279609279, recall = 0.6571428571428571, f1 = 0.6861904761904761 }, micro = { precision = 0.6571428571428571, recall = 0.6571428571428571, f1 = 0.6571428571428571 } } },
    { name = "subset_labels", options = { num_classes = 3, labels = { 3, 1 } }, predictions = { 1, 2, 2, 3, 1, 2, 3, 1 }, targets = { 1, 2, 3, 3, 2, 2, 1, 1 }, weights = { 1.0, 2.0, 0.5, 0.0, 1.5, 2.0, 1.0, 0.75 }, expected = { accuracy = 0.6571428571428571, classes = {
    { class_id = 3, precision = 0.0, recall = 0.0, f1 = 0.0, support = 0.5 },
    { class_id = 1, precision = 0.5384615384615384, recall = 0.6363636363636364, f1 = 0.5833333333333334, support = 2.75 },
}, macro = { precision = 0.2692307692307692, recall = 0.3181818181818182, f1 = 0.2916666666666667 }, weighted = { precision = 0.45562130177514787, recall = 0.5384615384615384, f1 = 0.4935897435897436 }, micro = { precision = 0.4117647058823529, recall = 0.5384615384615384, f1 = 0.4666666666666667 } } },
    { name = "unweighted", options = { num_classes = 3 }, predictions = { 1, 2, 3, 1, 2 }, targets = { 1, 3, 3, 1, 2 }, weights = nil, expected = { accuracy = 0.8, classes = {
    { class_id = 1, precision = 1.0, recall = 1.0, f1 = 1.0, support = 2.0 },
    { class_id = 2, precision = 0.5, recall = 1.0, f1 = 0.6666666666666666, support = 1.0 },
    { class_id = 3, precision = 1.0, recall = 0.5, f1 = 0.6666666666666666, support = 2.0 },
}, macro = { precision = 0.8333333333333334, recall = 0.8333333333333334, f1 = 0.7777777777777777 }, weighted = { precision = 0.9, recall = 0.8, f1 = 0.8 }, micro = { precision = 0.8, recall = 0.8, f1 = 0.8 } } },
},
}
