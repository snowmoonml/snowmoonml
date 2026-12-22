-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("tanh", { -1, 0, 1 }, {}, { -0.76159416, 0, 0.76159416 }, 1e-6)
check.gradient(sm.tanh, { sm.tensor({ -1, 0, 1 }) })
