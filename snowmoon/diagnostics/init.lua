-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local performance = require("snowmoon.diagnostics.performance")
local provenance = require("snowmoon.diagnostics.provenance")

return {
    config_hash = provenance.config_hash,
    rank_seed = provenance.rank_seed,
    hardware = provenance.hardware,
    health = provenance.health,
    memory = provenance.memory,
    provenance = provenance.provenance,
    preflight = provenance.preflight,
    training_flops = performance.training_flops,
    training_efficiency = performance.training_efficiency,
}
