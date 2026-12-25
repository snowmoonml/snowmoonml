-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local classification = require("snowmoon.metrics.classification")
local multilabel = require("snowmoon.metrics.multilabel")

return function(options)
    if options ~= nil and options.num_labels ~= nil then
        return multilabel.multilabel_hamming(options)
    end
    return classification.hamming(options)
end
