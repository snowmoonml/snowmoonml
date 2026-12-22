-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

require("tests.nn.module_test")
require("tests.nn.linear_test")
require("tests.nn.activation_test")
require("tests.ops.composites.cross_entropy_test")
require("tests.optim.sgd_test")
require("tests.optim.adamw_test")
require("tests.data.mnist")

print("PASS training layers, cross-entropy gradients, SGD, AdamW, and MNIST batching")
