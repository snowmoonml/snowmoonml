-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local order = require("snowmoon.backend.cuda.order_source")
local classification = require("snowmoon.backend.cuda.classification_source")
local nonzero = require("snowmoon.backend.cuda.nonzero_source")
local declarations_module = require("snowmoon.backend.cuda.kernels.declarations")
local helpers = require("snowmoon.backend.cuda.kernels.helpers")

local kernels = table.concat({
    require("snowmoon.backend.cuda.kernels.quantized"),
    require("snowmoon.backend.cuda.kernels.indexed"),
    helpers.bfloat16_helpers,
    helpers.softmax_input_helper,
    require("snowmoon.backend.cuda.kernels.tensor"),
    require("snowmoon.backend.cuda.kernels.random"),
    helpers.dropout_helper,
    require("snowmoon.backend.cuda.kernels.pointwise"),
    require("snowmoon.backend.cuda.kernels.reductions"),
    require("snowmoon.backend.cuda.kernels.layers"),
    require("snowmoon.backend.cuda.kernels.group_norm"),
    require("snowmoon.backend.cuda.kernels.cross_entropy"),
    require("snowmoon.backend.cuda.kernels.softmax"),
})

local declarations = declarations_module.declarations .. order.declarations
    .. classification.declarations .. nonzero.declarations
local preamble = declarations .. "\nenum { " .. table.concat(declarations_module.names, ", ")
    .. " };\n" .. helpers.pointwise_helpers
return {
    declarations = declarations,
    codes = declarations_module.codes,
    pointwise_preamble = preamble,
    source = preamble .. kernels .. order.kernels .. classification.kernels .. nonzero.kernels,
    attention_preamble = "typedef unsigned long long sm_index;\n"
        .. helpers.bfloat16_helpers .. helpers.dropout_helper,
    max_fused_inputs = declarations_module.max_fused_inputs,
}
