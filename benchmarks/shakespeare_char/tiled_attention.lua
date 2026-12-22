-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local backend = require("snowmoon.backend.cuda.tiled_attention")
local tiled = require("snowmoon.ops.composites.tiled_attention")
local tape = require("snowmoon.autograd.tape")

local candidate = { forwards = 0, backwards = 0 }
local normalize = os.getenv("SNOWMOON_TILED_NORMALIZE_WEIGHTS") == "1"
local direct_row_sum = os.getenv("SNOWMOON_TILED_ROW_SUM") == "1"

local function attention(row_sum, query, key, value, _, divisor, probability, seed)
    candidate.forwards = candidate.forwards + 1
    return tiled.call(query, key, value, divisor, probability, seed, normalize, row_sum)
end

function candidate.attention(...)
    return attention(direct_row_sum, ...)
end

function candidate.with_row_sum(...)
    return attention(true, ...)
end

function candidate.install()
    local backward = backend.backward
    backend.backward = function(...)
        candidate.backwards = candidate.backwards + 1
        return backward(...)
    end

    local model_name = "examples.tiny_gpt.shakespeare_char_model"
    local make_model = require(model_name)
    package.loaded[model_name] = function(...)
        local model = make_model(...)
        for _, block in ipairs(model.blocks) do
            local eager = block.attention._scaled_attention
            block.attention._scaled_attention = function(...)
                if tape.recording() then return candidate.attention(...) end
                return eager(...)
            end
        end
        return model
    end
end

return candidate
