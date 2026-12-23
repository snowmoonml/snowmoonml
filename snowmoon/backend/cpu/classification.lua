-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return function(output, predictions, targets, mask, plan)
    local result = output.buffer.data
    local ids, labels = predictions.buffer.data, targets.buffer.data
    local included = mask and mask.buffer.data
    for row = 0, targets.count - 1 do
        local label = labels[targets.offset + row]
        if label ~= plan.ignore and (not included or included[mask.offset + row] ~= 0) then
            local first = predictions.offset + row * plan.k
            local correct, invalid = false, label < 1 or label > plan.classes
            for index = first, first + plan.k - 1 do
                local id = ids[index]
                invalid = invalid or id < 1 or id > plan.classes
                correct = correct or id == label
            end
            if invalid then
                result[0] = 1
            else
                result[1] = result[1] + 1
                if plan.iou then
                    local truth = tonumber(label) - 1
                    result[2 + truth] = result[2 + truth] + 1
                    for index = first, first + plan.k - 1 do
                        local predicted = tonumber(ids[index]) - 1
                        result[2 + plan.classes + predicted] = result[2 + plan.classes + predicted] + 1
                    end
                    if correct then
                        result[2 + 2 * plan.classes + truth] = result[2 + 2 * plan.classes + truth] + 1
                    end
                elseif correct then
                    result[2] = result[2] + 1
                end
            end
        end
    end
end
