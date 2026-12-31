-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local precision = require("snowmoon.core.precision")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local registry = require("snowmoon.ops.registry")
local cuda = require("snowmoon.backend.cuda.matmul")
local matmul_shape = require("snowmoon.ops.primitives.matmul")

local enabled = os.getenv("SMOLLM_DIRECT_BF16_GEMM") == "1"

registry.define{
    name = "benchmark_bf16_projection", arity = 2, internal = true, bfloat16 = true,
    shape = function(inputs)
        local plan = matmul_shape(inputs)
        plan.dtype = "bfloat16"
        return plan
    end,
    forward = { cuda = cuda.forward },
}

return function(input, weight)
    if enabled and input:device() == "cuda" and input:dtype() == "bfloat16" and weight:dtype() == "bfloat16"
        and precision.get("matmul") == "bfloat16" and precision.get("autocast") == "float32"
        and not precision.is_deterministic() and not capture.current() and not replay.current()
        and not tape.recording() and not registry.forward_active() then
        return registry.call("benchmark_bf16_projection", input, weight)
    end
end
