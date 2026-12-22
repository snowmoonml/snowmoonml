-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local nn = sm.nn

local workload = {
    batch_size = 64, dense_features = 13, width = 16, slots = 6,
    table_sizes = { 53, 127, 257, 521 },
    optimizer = { lr = 0.001, eps = 1e-4 },
}

local function forward(self, batch, observe)
    local dense = self.relu(self.dense_out(self.relu(self.dense_in(batch.dense))))
    local features = { dense }
    if observe then observe("dense projection", dense) end
    for field, embedding in ipairs(self.embeddings) do
        local pooled = embedding(batch.ids[field], batch.offsets[field])
        features[field + 1] = pooled
        if observe then observe("pooled field " .. field, pooled) end
    end

    -- Evaluate the first top-layer affine transform by feature groups.
    local width = workload.width
    local weight = self.top.weight
    local hidden = dense:matmul(weight:slice(2, 1, width):transpose(1, 2)) + self.top.bias
    local column = width
    for row = 2, #features do
        for col = 1, row - 1 do
            local dot = (features[row] * features[col]):sum(2, true)
            column = column + 1
            hidden = hidden + dot * weight:select(2, column)
            if observe then observe(("interaction %d,%d"):format(row, col), dot) end
        end
    end
    if observe then observe("top affine", hidden) end
    return self.output(self.relu(hidden))
end

function workload.model(device)
    local width = workload.width
    local field_count = #workload.table_sizes + 1
    local dense_in = nn.Linear(workload.dense_features, 32, 1731, device)
    local dense_out = nn.Linear(32, width, 1732, device)
    local top = nn.Linear(width + field_count * (field_count - 1) / 2, 32, 1733, device)
    local output = nn.Linear(32, 1, 1734, device)
    local embeddings, children = {}, { dense_in, dense_out, top, output }
    for field, size in ipairs(workload.table_sizes) do
        local embedding = nn.EmbeddingBag(size, width, { seed = 1740 + field, device = device, mode = "sum" })
        embeddings[field], children[#children + 1] = embedding, embedding
    end
    local model = nn.Module(forward, nil, children)
    model.dense_in, model.dense_out, model.top, model.output = dense_in, dense_out, top, output
    model.embeddings, model.relu = embeddings, nn.ReLU()
    return model
end

function workload.batch(batch_size, draw, hot)
    local batch = { dense = {}, labels = {}, ids = {} }
    for i = 1, batch_size * workload.dense_features do batch.dense[i] = 2 * draw() - 1 end
    for row = 1, batch_size do batch.labels[row] = math.floor(2 * draw()) end
    for field, size in ipairs(workload.table_sizes) do
        local ids = {}
        for row = 1, batch_size do
            local length = (row + field * 3) % (workload.slots + 1)
            if hot then
                if field == 1 or row % 11 == 0 then length = 0
                elseif field < 4 then length = workload.slots end
            end
            for slot = 1, workload.slots do
                local id = 0
                if slot <= length then
                    if hot and field < 4 then
                        id = field == 3 and slot == 1 and row % 7 == 0 and 3 or 2
                    else
                        id = slot <= 2 and (2 + row % 4) or (2 + math.floor(draw() * (size - 2)))
                    end
                end
                ids[#ids + 1] = id
            end
        end
        batch.ids[field] = ids
    end
    return batch
end

function workload.bind(batch, batch_size, device)
    local options = { device = device }
    local packed = {
        dense = sm.tensor(batch.dense, { batch_size, workload.dense_features }, options),
        labels = sm.tensor(batch.labels, { batch_size, 1 }, options),
        ids = {}, offsets = {},
    }
    for field, ids in ipairs(batch.ids) do
        local values, offsets = {}, { 0 }
        for row = 1, batch_size do
            for slot = 1, workload.slots do
                local id = ids[(row - 1) * workload.slots + slot]
                if id ~= 0 then values[#values + 1] = id end
            end
            offsets[row + 1] = #values
        end
        packed.ids[field] = sm.indices(values, nil, options)
        packed.offsets[field] = sm.indices(offsets, nil, options)
    end
    return packed
end

workload.loss = sm.nn.binary_cross_entropy_with_logits

return workload
