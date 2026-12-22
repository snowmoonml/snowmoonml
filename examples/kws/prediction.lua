-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local prediction = {}

function prediction.top1(logits, row, classes)
    local index, best = 1, logits:get(row, 1)
    for class = 2, classes do
        local value = logits:get(row, class)
        if value > best then index, best = class, value end
    end
    return index, best
end

function prediction.score(logits, row, classes)
    local index, best = prediction.top1(logits, row, classes)
    local sum = 0
    for class = 1, classes do sum = sum + math.exp(logits:get(row, class) - best) end
    return index, 1 / sum
end

return prediction
