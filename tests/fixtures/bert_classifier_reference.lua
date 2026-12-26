-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Independent NumPy classifier head reference derived from bert_reference pooled output.
return {
  num_labels = 3,
  weight = { shape = { 3, 4 }, values = { 0.1, -0.2, 0.3, 0.4, -0.3, 0.2, 0.1, -0.4, 0.5, 0.1, -0.2, 0.3 } },
  bias = { shape = { 3 }, values = { 0.1, -0.2, 0.05 } },
  expected_logits = { shape = { 2, 3 }, values = { -0.09328709290363693, -0.18889107601762214, 0.18948019650424952, -0.08088954555163397, -0.2126291458868214, 0.20281421854565213 } },
}
