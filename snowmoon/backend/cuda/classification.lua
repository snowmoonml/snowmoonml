-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local dtype = require("snowmoon.core.dtype")

return function(output, predictions, targets, mask, plan)
    if targets.count == 0 then return end
    local args = ffi.new("sm_classification[1]", {{
        output = ffi.cast("sm_index *", output.buffer.data),
        predictions = predictions.buffer.data + predictions.offset,
        targets = targets.buffer.data + targets.offset,
        mask = mask and mask.buffer.data + mask.offset or nil,
        samples = targets.count, classes = plan.classes, k = plan.k,
        ignore = plan.ignore or 0, has_ignore = plan.ignore ~= nil and 1 or 0,
        predictions64 = predictions.buffer.dtype == "int64" and 1 or 0,
        targets64 = targets.buffer.dtype == "int64" and 1 or 0,
        mask_type = mask and dtype.resolve(mask.buffer.dtype).copy_code or 0,
        iou = plan.iou and 1 or 0,
    }})
    compiler.enqueue("sm_classification_counts", targets.count, args, output, { predictions, targets, mask })
end
