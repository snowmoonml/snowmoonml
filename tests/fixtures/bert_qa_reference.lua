-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Independent NumPy question-answering head reference derived from bert_reference hidden sequence.
return {
  weight = { shape = { 2, 4 }, values = { 0.15, -0.25, 0.35, 0.45, -0.2, 0.3, -0.1, 0.5 } },
  bias = { shape = { 2 }, values = { 0.05, -0.15 } },
  expected_start = { shape = { 2, 2 }, values = { -0.30482550946218157, -0.29959425035215537, -0.3165685141595338, -0.3037065644012298 } },
  expected_end = { shape = { 2, 2 }, values = { -0.5066097930044704, -0.3785710053929723, -0.4621562513092241, -0.35916399654886033 } },
}
