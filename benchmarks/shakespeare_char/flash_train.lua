-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local bridge = require("benchmarks.shakespeare_char.flash_bridge")(assert(os.getenv("SNOWMOON_FLASH_LIBRARY")))
bridge.install()
dofile("examples/tiny_gpt/shakespeare_char.lua")
assert(bridge.forwards > 0 and bridge.forwards == bridge.backwards, "training did not exercise tiled attention")
bridge.report()
