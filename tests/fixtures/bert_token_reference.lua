-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Independent NumPy token-classification head reference derived from bert_reference hidden sequence.
return {
  num_labels = 3,
  weight = { shape = { 3, 4 }, values = { 0.1, -0.2, 0.3, 0.4, -0.3, 0.2, 0.1, -0.4, 0.5, 0.1, -0.2, 0.3 } },
  bias = { shape = { 3 }, values = { 0.05, -0.1, 0.15 } },
  expected_logits = { shape = { 2, 2, 3 }, values = { -0.26446480287011753, 0.22574911276635531, -0.05298222609386968, -0.257574408292246, 0.1933862611561312, 0.07975926131285338, -0.27353321434133, 0.22318428815275373, -0.00953522204703941, -0.2599043369146611, 0.1969760011524818, 0.07596264295979631 } },
}
