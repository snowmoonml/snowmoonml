-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Generated from NumPy references implementing scikit-learn/TorchMetrics ranking and confusion matrix semantics.
return {
    confusion_cases = {
        {
            name = "counts_streaming",
            options = {
                num_classes = 3
            },
            updates = {
                {
                    predictions = {
                        shape = { 4 },
                        values = { 1, 3, 2, 2 }
                    },
                    targets = {
                        shape = { 4 },
                        values = { 1, 1, 2, 3 }
                    },
                    mask = {
                        shape = { 4 },
                        values = { true, false, true, true }
                    }
                },
                {
                    predictions = {
                        shape = { 6 },
                        values = { 1, 3, 2, 1, 2, 2 }
                    },
                    targets = {
                        shape = { 6 },
                        values = { 2, 3, 2, 1, 2, 0 }
                    },
                    mask = {
                        shape = { 6 },
                        values = { true, true, true, true, true, false }
                    }
                }
            },
            expected = {
                { 2, 0, 0 },
                { 1, 3, 0 },
                { 0, 1, 1 }
            }
        },
        {
            name = "normalize_true",
            options = {
                num_classes = 3,
                normalize = "true"
            },
            updates = {
                {
                    predictions = {
                        shape = { 7 },
                        values = { 1, 1, 3, 2, 2, 3, 1 }
                    },
                    targets = {
                        shape = { 7 },
                        values = { 1, 2, 3, 2, 3, 1, 2 }
                    }
                }
            },
            expected = {
                { 0.5, 0.0, 0.5 },
                { 0.6666666666666666, 0.3333333333333333, 0.0 },
                { 0.0, 0.5, 0.5 }
            }
        },
        {
            name = "normalize_pred",
            options = {
                num_classes = 3,
                normalize = "pred"
            },
            updates = {
                {
                    predictions = {
                        shape = { 7 },
                        values = { 1, 1, 3, 2, 2, 3, 1 }
                    },
                    targets = {
                        shape = { 7 },
                        values = { 1, 2, 3, 2, 3, 1, 2 }
                    }
                }
            },
            expected = {
                { 0.3333333333333333, 0.0, 0.5 },
                { 0.6666666666666666, 0.5, 0.0 },
                { 0.0, 0.5, 0.5 }
            }
        },
        {
            name = "normalize_all",
            options = {
                num_classes = 3,
                normalize = "all"
            },
            updates = {
                {
                    predictions = {
                        shape = { 7 },
                        values = { 1, 1, 3, 2, 2, 3, 1 }
                    },
                    targets = {
                        shape = { 7 },
                        values = { 1, 2, 3, 2, 3, 1, 2 }
                    }
                }
            },
            expected = {
                { 0.14285714285714285, 0.0, 0.14285714285714285 },
                { 0.2857142857142857, 0.14285714285714285, 0.0 },
                { 0.0, 0.14285714285714285, 0.14285714285714285 }
            }
        },
        {
            name = "ignore_and_mask",
            options = {
                num_classes = 3,
                ignore_index = 0
            },
            updates = {
                {
                    predictions = {
                        shape = { 7 },
                        values = { 1, 2, 3, 1, 2, 3, 2 }
                    },
                    targets = {
                        shape = { 7 },
                        values = { 1, 2, 0, 3, 2, 3, 2 }
                    },
                    mask = {
                        shape = { 7 },
                        values = { true, false, true, true, false, true, true }
                    }
                }
            },
            expected = {
                { 1, 0, 0 },
                { 0, 1, 0 },
                { 1, 0, 1 }
            }
        },
        {
            name = "logits_axis",
            options = {
                num_classes = 3,
                axis = 2
            },
            updates = {
                {
                    logits = {
                        shape = { 2, 3, 4 },
                        values = { 2.0, 0.10000000149011612, 1.5, 0.20000000298023224, 0.0, 0.30000001192092896, 0.10000000149011612, 2.5, 0.5, 2.0, 0.20000000298023224, 1.0, 0.20000000298023224, 1.0, 0.30000001192092896, 0.10000000149011612, 2.0999999046325684, 0.20000000298023224, 1.2000000476837158, 0.0, 0.4000000059604645, 1.5, 0.699999988079071, 2.200000047683716 }
                    },
                    targets = {
                        shape = { 2, 4 },
                        values = { 1, 3, 3, 2, 2, 1, 2, 3 }
                    },
                    axis = 2
                }
            },
            expected = {
                { 1, 0, 1 },
                { 0, 3, 0 },
                { 1, 0, 2 }
            }
        }
    },
    ranking_cases = {
        {
            name = "binary_doc_auc",
            mode = "roc_auc",
            options = {},
            batches = {
                {
                    scores = {
                        shape = { 4 },
                        values = { 0.10000000149011612, 0.4000000059604645, 0.3499999940395355, 0.800000011920929 }
                    },
                    targets = {
                        shape = { 4 },
                        values = { 1, 1, 2, 2 }
                    }
                }
            },
            expected = 0.75
        },
        {
            name = "binary_doc_ap",
            mode = "average_precision",
            options = {},
            batches = {
                {
                    scores = {
                        shape = { 4 },
                        values = { 0.10000000149011612, 0.4000000059604645, 0.3499999940395355, 0.800000011920929 }
                    },
                    targets = {
                        shape = { 4 },
                        values = { 1, 1, 2, 2 }
                    }
                }
            },
            expected = 0.8333333333333333
        },
        {
            name = "binary_ties_stream_roc_auc",
            mode = "roc_auc",
            options = {
                ignore_index = 0
            },
            batches = {
                {
                    scores = {
                        shape = { 4 },
                        values = { 0.5, 0.5, 0.20000000298023224, 0.800000011920929 }
                    },
                    targets = {
                        shape = { 4 },
                        values = { 2, 1, 1, 2 }
                    },
                    mask = {
                        shape = { 4 },
                        values = { true, true, false, true }
                    }
                },
                {
                    scores = {
                        shape = { 4 },
                        values = { 0.10000000149011612, 0.5, 0.699999988079071, 0.5 }
                    },
                    targets = {
                        shape = { 4 },
                        values = { 2, 1, 2, 0 }
                    },
                    mask = {
                        shape = { 4 },
                        values = { true, true, true, true }
                    }
                }
            },
            expected = 0.625
        },
        {
            name = "binary_ties_stream_average_precision",
            mode = "average_precision",
            options = {
                ignore_index = 0
            },
            batches = {
                {
                    scores = {
                        shape = { 4 },
                        values = { 0.5, 0.5, 0.20000000298023224, 0.800000011920929 }
                    },
                    targets = {
                        shape = { 4 },
                        values = { 2, 1, 1, 2 }
                    },
                    mask = {
                        shape = { 4 },
                        values = { true, true, false, true }
                    }
                },
                {
                    scores = {
                        shape = { 4 },
                        values = { 0.10000000149011612, 0.5, 0.699999988079071, 0.5 }
                    },
                    targets = {
                        shape = { 4 },
                        values = { 2, 1, 2, 0 }
                    },
                    mask = {
                        shape = { 4 },
                        values = { true, true, true, true }
                    }
                }
            },
            expected = 0.8166666666666667
        },
        {
            name = "binary_pos1_roc_auc",
            mode = "roc_auc",
            options = {
                positive_label = 1
            },
            batches = {
                {
                    scores = {
                        shape = { 5 },
                        values = { 0.20000000298023224, 0.800000011920929, 0.6000000238418579, 0.10000000149011612, 0.5 }
                    },
                    targets = {
                        shape = { 5 },
                        values = { 1, 2, 2, 1, 1 }
                    }
                }
            },
            expected = 0.0
        },
        {
            name = "binary_pos1_average_precision",
            mode = "average_precision",
            options = {
                positive_label = 1
            },
            batches = {
                {
                    scores = {
                        shape = { 5 },
                        values = { 0.20000000298023224, 0.800000011920929, 0.6000000238418579, 0.10000000149011612, 0.5 }
                    },
                    targets = {
                        shape = { 5 },
                        values = { 1, 2, 2, 1, 1 }
                    }
                }
            },
            expected = 0.47777777777777775
        },
        {
            name = "binary_partial_auc_0.25",
            mode = "roc_auc",
            options = {
                max_fpr = 0.25
            },
            batches = {
                {
                    scores = {
                        shape = { 6 },
                        values = { 0.8999999761581421, 0.699999988079071, 0.6000000238418579, 0.4000000059604645, 0.30000001192092896, 0.10000000149011612 }
                    },
                    targets = {
                        shape = { 6 },
                        values = { 2, 1, 2, 1, 2, 1 }
                    }
                }
            },
            expected = 0.6190476190476191
        },
        {
            name = "binary_partial_auc_0.5",
            mode = "roc_auc",
            options = {
                max_fpr = 0.5
            },
            batches = {
                {
                    scores = {
                        shape = { 6 },
                        values = { 0.8999999761581421, 0.699999988079071, 0.6000000238418579, 0.4000000059604645, 0.30000001192092896, 0.10000000149011612 }
                    },
                    targets = {
                        shape = { 6 },
                        values = { 2, 1, 2, 1, 2, 1 }
                    }
                }
            },
            expected = 0.6296296296296297
        },
        {
            name = "binary_partial_auc_0.8",
            mode = "roc_auc",
            options = {
                max_fpr = 0.8
            },
            batches = {
                {
                    scores = {
                        shape = { 6 },
                        values = { 0.8999999761581421, 0.699999988079071, 0.6000000238418579, 0.4000000059604645, 0.30000001192092896, 0.10000000149011612 }
                    },
                    targets = {
                        shape = { 6 },
                        values = { 2, 1, 2, 1, 2, 1 }
                    }
                }
            },
            expected = 0.6527777777777778
        },
        {
            name = "multiclass_roc_auc_macro",
            mode = "roc_auc",
            options = {
                average = "macro"
            },
            batches = {
                {
                    scores = {
                        shape = { 6, 3 },
                        values = { 0.699999988079071, 0.20000000298023224, 0.10000000149011612, 0.4000000059604645, 0.30000001192092896, 0.30000001192092896, 0.10000000149011612, 0.800000011920929, 0.10000000149011612, 0.20000000298023224, 0.30000001192092896, 0.5, 0.4000000059604645, 0.4000000059604645, 0.20000000298023224, 0.10000000149011612, 0.20000000298023224, 0.699999988079071 }
                    },
                    targets = {
                        shape = { 6 },
                        values = { 1, 1, 2, 2, 3, 3 }
                    }
                }
            },
            expected = 0.8333333333333334
        },
        {
            name = "multiclass_roc_auc_weighted",
            mode = "roc_auc",
            options = {
                average = "weighted"
            },
            batches = {
                {
                    scores = {
                        shape = { 6, 3 },
                        values = { 0.699999988079071, 0.20000000298023224, 0.10000000149011612, 0.4000000059604645, 0.30000001192092896, 0.30000001192092896, 0.10000000149011612, 0.800000011920929, 0.10000000149011612, 0.20000000298023224, 0.30000001192092896, 0.5, 0.4000000059604645, 0.4000000059604645, 0.20000000298023224, 0.10000000149011612, 0.20000000298023224, 0.699999988079071 }
                    },
                    targets = {
                        shape = { 6 },
                        values = { 1, 1, 2, 2, 3, 3 }
                    }
                }
            },
            expected = 0.8333333333333334
        },
        {
            name = "multiclass_roc_auc_none",
            mode = "roc_auc",
            options = {
                average = "none"
            },
            batches = {
                {
                    scores = {
                        shape = { 6, 3 },
                        values = { 0.699999988079071, 0.20000000298023224, 0.10000000149011612, 0.4000000059604645, 0.30000001192092896, 0.30000001192092896, 0.10000000149011612, 0.800000011920929, 0.10000000149011612, 0.20000000298023224, 0.30000001192092896, 0.5, 0.4000000059604645, 0.4000000059604645, 0.20000000298023224, 0.10000000149011612, 0.20000000298023224, 0.699999988079071 }
                    },
                    targets = {
                        shape = { 6 },
                        values = { 1, 1, 2, 2, 3, 3 }
                    }
                }
            },
            expected = { 0.9375, 0.8125, 0.75 }
        },
        {
            name = "multiclass_average_precision_macro",
            mode = "average_precision",
            options = {
                average = "macro"
            },
            batches = {
                {
                    scores = {
                        shape = { 6, 3 },
                        values = { 0.699999988079071, 0.20000000298023224, 0.10000000149011612, 0.4000000059604645, 0.30000001192092896, 0.30000001192092896, 0.10000000149011612, 0.800000011920929, 0.10000000149011612, 0.20000000298023224, 0.30000001192092896, 0.5, 0.4000000059604645, 0.4000000059604645, 0.20000000298023224, 0.10000000149011612, 0.20000000298023224, 0.699999988079071 }
                    },
                    targets = {
                        shape = { 6 },
                        values = { 1, 1, 2, 2, 3, 3 }
                    }
                }
            },
            expected = 0.7777777777777777
        },
        {
            name = "multiclass_average_precision_weighted",
            mode = "average_precision",
            options = {
                average = "weighted"
            },
            batches = {
                {
                    scores = {
                        shape = { 6, 3 },
                        values = { 0.699999988079071, 0.20000000298023224, 0.10000000149011612, 0.4000000059604645, 0.30000001192092896, 0.30000001192092896, 0.10000000149011612, 0.800000011920929, 0.10000000149011612, 0.20000000298023224, 0.30000001192092896, 0.5, 0.4000000059604645, 0.4000000059604645, 0.20000000298023224, 0.10000000149011612, 0.20000000298023224, 0.699999988079071 }
                    },
                    targets = {
                        shape = { 6 },
                        values = { 1, 1, 2, 2, 3, 3 }
                    }
                }
            },
            expected = 0.7777777777777777
        },
        {
            name = "multiclass_average_precision_none",
            mode = "average_precision",
            options = {
                average = "none"
            },
            batches = {
                {
                    scores = {
                        shape = { 6, 3 },
                        values = { 0.699999988079071, 0.20000000298023224, 0.10000000149011612, 0.4000000059604645, 0.30000001192092896, 0.30000001192092896, 0.10000000149011612, 0.800000011920929, 0.10000000149011612, 0.20000000298023224, 0.30000001192092896, 0.5, 0.4000000059604645, 0.4000000059604645, 0.20000000298023224, 0.10000000149011612, 0.20000000298023224, 0.699999988079071 }
                    },
                    targets = {
                        shape = { 6 },
                        values = { 1, 1, 2, 2, 3, 3 }
                    }
                }
            },
            expected = { 0.8333333333333333, 0.75, 0.75 }
        },
        {
            name = "multiclass_stream_roc_auc_macro",
            mode = "roc_auc",
            options = {
                average = "macro",
                ignore_index = 0
            },
            batches = {
                {
                    scores = {
                        shape = { 2, 3 },
                        values = { 0.6000000238418579, 0.20000000298023224, 0.20000000298023224, 0.10000000149011612, 0.699999988079071, 0.20000000298023224 }
                    },
                    targets = {
                        shape = { 2 },
                        values = { 1, 2 }
                    },
                    mask = {
                        shape = { 2 },
                        values = { true, true }
                    }
                },
                {
                    scores = {
                        shape = { 3, 3 },
                        values = { 0.30000001192092896, 0.30000001192092896, 0.4000000059604645, 0.800000011920929, 0.10000000149011612, 0.10000000149011612, 0.25, 0.5, 0.25 }
                    },
                    targets = {
                        shape = { 3 },
                        values = { 0, 2, 3 }
                    },
                    mask = {
                        shape = { 3 },
                        values = { true, false, true }
                    }
                }
            },
            expected = 1.0
        },
        {
            name = "multiclass_stream_roc_auc_weighted",
            mode = "roc_auc",
            options = {
                average = "weighted",
                ignore_index = 0
            },
            batches = {
                {
                    scores = {
                        shape = { 2, 3 },
                        values = { 0.6000000238418579, 0.20000000298023224, 0.20000000298023224, 0.10000000149011612, 0.699999988079071, 0.20000000298023224 }
                    },
                    targets = {
                        shape = { 2 },
                        values = { 1, 2 }
                    },
                    mask = {
                        shape = { 2 },
                        values = { true, true }
                    }
                },
                {
                    scores = {
                        shape = { 3, 3 },
                        values = { 0.30000001192092896, 0.30000001192092896, 0.4000000059604645, 0.800000011920929, 0.10000000149011612, 0.10000000149011612, 0.25, 0.5, 0.25 }
                    },
                    targets = {
                        shape = { 3 },
                        values = { 0, 2, 3 }
                    },
                    mask = {
                        shape = { 3 },
                        values = { true, false, true }
                    }
                }
            },
            expected = 1.0
        },
        {
            name = "multiclass_stream_roc_auc_none",
            mode = "roc_auc",
            options = {
                average = "none",
                ignore_index = 0
            },
            batches = {
                {
                    scores = {
                        shape = { 2, 3 },
                        values = { 0.6000000238418579, 0.20000000298023224, 0.20000000298023224, 0.10000000149011612, 0.699999988079071, 0.20000000298023224 }
                    },
                    targets = {
                        shape = { 2 },
                        values = { 1, 2 }
                    },
                    mask = {
                        shape = { 2 },
                        values = { true, true }
                    }
                },
                {
                    scores = {
                        shape = { 3, 3 },
                        values = { 0.30000001192092896, 0.30000001192092896, 0.4000000059604645, 0.800000011920929, 0.10000000149011612, 0.10000000149011612, 0.25, 0.5, 0.25 }
                    },
                    targets = {
                        shape = { 3 },
                        values = { 0, 2, 3 }
                    },
                    mask = {
                        shape = { 3 },
                        values = { true, false, true }
                    }
                }
            },
            expected = { 1.0, 1.0, 1.0 }
        },
        {
            name = "multiclass_stream_average_precision_macro",
            mode = "average_precision",
            options = {
                average = "macro",
                ignore_index = 0
            },
            batches = {
                {
                    scores = {
                        shape = { 2, 3 },
                        values = { 0.6000000238418579, 0.20000000298023224, 0.20000000298023224, 0.10000000149011612, 0.699999988079071, 0.20000000298023224 }
                    },
                    targets = {
                        shape = { 2 },
                        values = { 1, 2 }
                    },
                    mask = {
                        shape = { 2 },
                        values = { true, true }
                    }
                },
                {
                    scores = {
                        shape = { 3, 3 },
                        values = { 0.30000001192092896, 0.30000001192092896, 0.4000000059604645, 0.800000011920929, 0.10000000149011612, 0.10000000149011612, 0.25, 0.5, 0.25 }
                    },
                    targets = {
                        shape = { 3 },
                        values = { 0, 2, 3 }
                    },
                    mask = {
                        shape = { 3 },
                        values = { true, false, true }
                    }
                }
            },
            expected = 1.0
        },
        {
            name = "multiclass_stream_average_precision_weighted",
            mode = "average_precision",
            options = {
                average = "weighted",
                ignore_index = 0
            },
            batches = {
                {
                    scores = {
                        shape = { 2, 3 },
                        values = { 0.6000000238418579, 0.20000000298023224, 0.20000000298023224, 0.10000000149011612, 0.699999988079071, 0.20000000298023224 }
                    },
                    targets = {
                        shape = { 2 },
                        values = { 1, 2 }
                    },
                    mask = {
                        shape = { 2 },
                        values = { true, true }
                    }
                },
                {
                    scores = {
                        shape = { 3, 3 },
                        values = { 0.30000001192092896, 0.30000001192092896, 0.4000000059604645, 0.800000011920929, 0.10000000149011612, 0.10000000149011612, 0.25, 0.5, 0.25 }
                    },
                    targets = {
                        shape = { 3 },
                        values = { 0, 2, 3 }
                    },
                    mask = {
                        shape = { 3 },
                        values = { true, false, true }
                    }
                }
            },
            expected = 1.0
        },
        {
            name = "multiclass_stream_average_precision_none",
            mode = "average_precision",
            options = {
                average = "none",
                ignore_index = 0
            },
            batches = {
                {
                    scores = {
                        shape = { 2, 3 },
                        values = { 0.6000000238418579, 0.20000000298023224, 0.20000000298023224, 0.10000000149011612, 0.699999988079071, 0.20000000298023224 }
                    },
                    targets = {
                        shape = { 2 },
                        values = { 1, 2 }
                    },
                    mask = {
                        shape = { 2 },
                        values = { true, true }
                    }
                },
                {
                    scores = {
                        shape = { 3, 3 },
                        values = { 0.30000001192092896, 0.30000001192092896, 0.4000000059604645, 0.800000011920929, 0.10000000149011612, 0.10000000149011612, 0.25, 0.5, 0.25 }
                    },
                    targets = {
                        shape = { 3 },
                        values = { 0, 2, 3 }
                    },
                    mask = {
                        shape = { 3 },
                        values = { true, false, true }
                    }
                }
            },
            expected = { 1.0, 1.0, 1.0 }
        },
        {
            name = "multiclass_logits_roc_auc_explicit",
            mode = "roc_auc",
            options = {
                axis = 2,
                average = "macro",
                from_logits = true
            },
            batches = {
                {
                    scores = {
                        shape = { 2, 3, 4 },
                        values = { 2.0, 0.10000000149011612, 1.5, 0.20000000298023224, 0.0, 0.30000001192092896, 0.10000000149011612, 2.5, 0.5, 2.0, 0.20000000298023224, 1.0, 0.20000000298023224, 1.0, 0.30000001192092896, 0.10000000149011612, 2.0999999046325684, 0.20000000298023224, 1.2000000476837158, 0.0, 0.4000000059604645, 1.5, 0.699999988079071, 2.200000047683716 }
                    },
                    targets = {
                        shape = { 2, 4 },
                        values = { 1, 3, 3, 2, 2, 1, 2, 3 }
                    },
                    axis = 2
                }
            },
            expected = 0.9277777777777777
        },
        {
            name = "multiclass_logits_roc_auc_auto",
            mode = "roc_auc",
            options = {
                axis = 2,
                average = "macro"
            },
            batches = {
                {
                    scores = {
                        shape = { 2, 3, 4 },
                        values = { 2.0, 0.10000000149011612, 1.5, 0.20000000298023224, 0.0, 0.30000001192092896, 0.10000000149011612, 2.5, 0.5, 2.0, 0.20000000298023224, 1.0, 0.20000000298023224, 1.0, 0.30000001192092896, 0.10000000149011612, 2.0999999046325684, 0.20000000298023224, 1.2000000476837158, 0.0, 0.4000000059604645, 1.5, 0.699999988079071, 2.200000047683716 }
                    },
                    targets = {
                        shape = { 2, 4 },
                        values = { 1, 3, 3, 2, 2, 1, 2, 3 }
                    },
                    axis = 2
                }
            },
            expected = 0.9277777777777777
        },
        {
            name = "multiclass_logits_average_precision_explicit",
            mode = "average_precision",
            options = {
                axis = 2,
                average = "macro",
                from_logits = true
            },
            batches = {
                {
                    scores = {
                        shape = { 2, 3, 4 },
                        values = { 2.0, 0.10000000149011612, 1.5, 0.20000000298023224, 0.0, 0.30000001192092896, 0.10000000149011612, 2.5, 0.5, 2.0, 0.20000000298023224, 1.0, 0.20000000298023224, 1.0, 0.30000001192092896, 0.10000000149011612, 2.0999999046325684, 0.20000000298023224, 1.2000000476837158, 0.0, 0.4000000059604645, 1.5, 0.699999988079071, 2.200000047683716 }
                    },
                    targets = {
                        shape = { 2, 4 },
                        values = { 1, 3, 3, 2, 2, 1, 2, 3 }
                    },
                    axis = 2
                }
            },
            expected = 0.8999999999999999
        },
        {
            name = "multiclass_logits_average_precision_auto",
            mode = "average_precision",
            options = {
                axis = 2,
                average = "macro"
            },
            batches = {
                {
                    scores = {
                        shape = { 2, 3, 4 },
                        values = { 2.0, 0.10000000149011612, 1.5, 0.20000000298023224, 0.0, 0.30000001192092896, 0.10000000149011612, 2.5, 0.5, 2.0, 0.20000000298023224, 1.0, 0.20000000298023224, 1.0, 0.30000001192092896, 0.10000000149011612, 2.0999999046325684, 0.20000000298023224, 1.2000000476837158, 0.0, 0.4000000059604645, 1.5, 0.699999988079071, 2.200000047683716 }
                    },
                    targets = {
                        shape = { 2, 4 },
                        values = { 1, 3, 3, 2, 2, 1, 2, 3 }
                    },
                    axis = 2
                }
            },
            expected = 0.8999999999999999
        },
        {
            name = "multiclass_absent_roc_auc_macro",
            mode = "roc_auc",
            options = {
                average = "macro"
            },
            batches = {
                {
                    scores = {
                        shape = { 4, 3 },
                        values = { 0.800000011920929, 0.10000000149011612, 0.10000000149011612, 0.20000000298023224, 0.699999988079071, 0.10000000149011612, 0.30000001192092896, 0.30000001192092896, 0.4000000059604645, 0.10000000149011612, 0.20000000298023224, 0.699999988079071 }
                    },
                    targets = {
                        shape = { 4 },
                        values = { 1, 2, 1, 2 }
                    }
                }
            },
            expected = 0.875
        },
        {
            name = "multiclass_absent_roc_auc_weighted",
            mode = "roc_auc",
            options = {
                average = "weighted"
            },
            batches = {
                {
                    scores = {
                        shape = { 4, 3 },
                        values = { 0.800000011920929, 0.10000000149011612, 0.10000000149011612, 0.20000000298023224, 0.699999988079071, 0.10000000149011612, 0.30000001192092896, 0.30000001192092896, 0.4000000059604645, 0.10000000149011612, 0.20000000298023224, 0.699999988079071 }
                    },
                    targets = {
                        shape = { 4 },
                        values = { 1, 2, 1, 2 }
                    }
                }
            },
            expected = 0.875
        },
        {
            name = "multiclass_absent_roc_auc_none",
            mode = "roc_auc",
            options = {
                average = "none"
            },
            batches = {
                {
                    scores = {
                        shape = { 4, 3 },
                        values = { 0.800000011920929, 0.10000000149011612, 0.10000000149011612, 0.20000000298023224, 0.699999988079071, 0.10000000149011612, 0.30000001192092896, 0.30000001192092896, 0.4000000059604645, 0.10000000149011612, 0.20000000298023224, 0.699999988079071 }
                    },
                    targets = {
                        shape = { 4 },
                        values = { 1, 2, 1, 2 }
                    }
                }
            },
            expected = { 1.0, 0.75, 0.0 }
        },
        {
            name = "multiclass_absent_average_precision_macro",
            mode = "average_precision",
            options = {
                average = "macro"
            },
            batches = {
                {
                    scores = {
                        shape = { 4, 3 },
                        values = { 0.800000011920929, 0.10000000149011612, 0.10000000149011612, 0.20000000298023224, 0.699999988079071, 0.10000000149011612, 0.30000001192092896, 0.30000001192092896, 0.4000000059604645, 0.10000000149011612, 0.20000000298023224, 0.699999988079071 }
                    },
                    targets = {
                        shape = { 4 },
                        values = { 1, 2, 1, 2 }
                    }
                }
            },
            expected = 0.9166666666666666
        },
        {
            name = "multiclass_absent_average_precision_weighted",
            mode = "average_precision",
            options = {
                average = "weighted"
            },
            batches = {
                {
                    scores = {
                        shape = { 4, 3 },
                        values = { 0.800000011920929, 0.10000000149011612, 0.10000000149011612, 0.20000000298023224, 0.699999988079071, 0.10000000149011612, 0.30000001192092896, 0.30000001192092896, 0.4000000059604645, 0.10000000149011612, 0.20000000298023224, 0.699999988079071 }
                    },
                    targets = {
                        shape = { 4 },
                        values = { 1, 2, 1, 2 }
                    }
                }
            },
            expected = 0.9166666666666666
        },
        {
            name = "multiclass_absent_average_precision_none",
            mode = "average_precision",
            options = {
                average = "none"
            },
            batches = {
                {
                    scores = {
                        shape = { 4, 3 },
                        values = { 0.800000011920929, 0.10000000149011612, 0.10000000149011612, 0.20000000298023224, 0.699999988079071, 0.10000000149011612, 0.30000001192092896, 0.30000001192092896, 0.4000000059604645, 0.10000000149011612, 0.20000000298023224, 0.699999988079071 }
                    },
                    targets = {
                        shape = { 4 },
                        values = { 1, 2, 1, 2 }
                    }
                }
            },
            expected = { 1.0, 0.8333333333333333, 0.0 }
        }
    }
}
