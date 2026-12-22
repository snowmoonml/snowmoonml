-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local tiled = require("benchmarks.shakespeare_char.tiled_attention")
tiled.install()
dofile("examples/tiny_gpt/shakespeare_char.lua")
assert(tiled.forwards > 0 and tiled.forwards == tiled.backwards, "training did not exercise native tiled attention")
print(("Tiled | %d forward | %d backward"):format(tiled.forwards, tiled.backwards))
