-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")

local adamw = {}

function adamw.prepare(parameter, gradient, first, second, step, settings, initialize)
    local beta1, beta2 = settings.beta1, settings.beta2
    return ffi.new("sm_adamw[1]", {{
        parameter = parameter.buffer.data + parameter.offset,
        gradient = gradient.buffer.data + gradient.offset,
        first = first.buffer.data, second = second.buffer.data,
        count = parameter.count,
        beta1 = beta1, beta2 = beta2, one_minus_beta1 = 1 - beta1, one_minus_beta2 = 1 - beta2,
        first_correction = 1 - beta1 ^ step, second_correction = 1 - beta2 ^ step,
        eps = settings.eps, lr = settings.lr, decay = settings.lr * settings.weight_decay,
        initialize = initialize and 1 or 0,
    }})
end

function adamw.run(args, keepalive)
    compiler.enqueue("sm_adamw_kernel", tonumber(args[0].count), args, keepalive)
end

return adamw
