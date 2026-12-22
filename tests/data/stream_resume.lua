-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")

local device, phase, folder, workers = arg[1], arg[2], arg[3], tonumber(arg[4])
local source = sm.data.lines(folder .. "/data.txt")
local mapper = require("tests.data.prefetch_mapper")
local function collate(lines)
    return lines, "training"
end
local stream = sm.data.stream(source, { batch_size = 3, collate = collate, collate_id = "regression-input-v1" })
local loader = workers and sm.data.prefetch(stream,
    { workers = workers, map = "tests.data.prefetch_mapper", timeout_ms = 10000 }) or stream
local layer = sm.nn.Linear(1, 1, { seed = 17, device = device })
local optimizer = sm.optim.AdamW(layer:parameters(), { lr = 0.05 })
local components = { model = layer, optimizer = optimizer, data = loader }
local updates = 0
if phase == "resumed" then
    sm.checkpoint.load(folder .. "/first.chk", components)
    updates = 4
    assert(stream:state_dict().position == 12)
    sm.checkpoint.save(folder .. "/loaded.chk", components)
end
for inputs, targets, ids in loader do
    if not workers then inputs, targets, ids = mapper(inputs, targets) end
    inputs, targets = inputs:to(device), targets:to(device)
    optimizer:zero_grad()
    local loss = sm.nn.mse_loss(layer(inputs), targets)
    loss:backward()
    optimizer:step()
    updates = updates + 1
    if updates > 4 then print(("%d %s %a"):format(updates, ids, loss:get())) end
    if phase == "first" and updates == 4 then break end
end
if phase ~= "first" then
    assert(updates == 9 and stream:state_dict().position == 25 and stream:state_dict().exhausted)
end
sm.checkpoint.save(folder .. "/" .. phase .. ".chk", components)
if workers then loader:close() end
source:close()
