-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local nn = sm.nn
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }

local function check_pair(module_factory, functional, inputs, loss_options)
    local first, second = {}, {}
    for index, value in ipairs(inputs) do
        first[index] = value:clone():requires_grad_(value:dtype() ~= "int32" and value:dtype() ~= "int64" and value:dtype() ~= "bool")
        second[index] = value:clone():requires_grad_(first[index]:requires_grad())
    end
    local module = module_factory(loss_options)
    assert(#module:parameters() == 0)
    assert(next(module:state_dict()) == nil)
    local output = module(unpack(first))
    local call = {}
    for index = 1, #second do call[index] = second[index] end
    call[#call + 1] = loss_options
    local expected = functional(unpack(call, 1, #call))
    assert((output - expected):abs():max():get() < 1e-6)
    local seed = output:numel() == 1 and nil or sm.ones(output:shape(), { device = device })
    output:backward(seed)
    expected:backward(seed)
    for index = 1, #inputs do
        if first[index]:requires_grad() then
            assert((first[index].grad - second[index].grad):abs():max():get() < 1e-5)
        end
    end
end

assert(nn.CrossEntropyLoss().forward == nn.CrossEntropyLoss().forward)
assert(nn.MSELoss().forward == nn.MSELoss().forward)
assert(nn.L1Loss().forward == nn.L1Loss().forward)
assert(nn.HuberLoss().forward == nn.HuberLoss().forward)
assert(nn.BCEWithLogitsLoss().forward == nn.BCEWithLogitsLoss().forward)
assert(nn.KLDivLoss().forward == nn.KLDivLoss().forward)

local logits = sm.tensor({ 1, 2, 0.5, -1, 0, 2 }, { 2, 3 }, options)
local labels = sm.indices({ 2, 3 }, { 2 }, { device = device })
check_pair(nn.CrossEntropyLoss, nn.cross_entropy, { logits, labels }, { reduction = "mean" })
local class_weights = sm.tensor({ 1, 2, 0.5 }, nil, options)
check_pair(nn.CrossEntropyLoss, nn.cross_entropy, { logits, labels }, {
    reduction = "sum", class_weight = class_weights, label_smoothing = 0.1,
})

local prediction = sm.tensor({ 0.2, -0.4, 1.3, 2.1 }, { 2, 2 }, options)
local target = sm.tensor({ 0.5, -0.25, 0.75, 1.5 }, { 2, 2 }, options)
check_pair(nn.MSELoss, nn.mse_loss, { prediction, target }, { reduction = "none" })
check_pair(nn.MSELoss, nn.mse_loss, { prediction, target }, { reduction = "sum" })
check_pair(nn.L1Loss, nn.l1_loss, { prediction, target }, { reduction = "mean" })
check_pair(nn.HuberLoss, nn.huber_loss, { prediction, target }, { reduction = "mean", delta = 0.5 })

local bce_logits = sm.tensor({ 0.5, -1, 2, 0.2 }, { 2, 2 }, options)
local bce_targets = sm.tensor({ 1, 0, 0.8, 0.1 }, { 2, 2 }, options)
check_pair(nn.BCEWithLogitsLoss, nn.binary_cross_entropy_with_logits, { bce_logits, bce_targets },
    { reduction = "mean", pos_weight = 2 })

local raw = sm.tensor({ 0.3, 0.1, 0.2, 0.4, 0.2, 0.5 }, { 2, 3 }, options)
local log_probs = nn.log_softmax(raw)
local probabilities = nn.softmax(sm.tensor({ 0.1, 0.1, 0.2, 0.3, 0.1, 0.1 }, { 2, 3 }, options))
check_pair(nn.KLDivLoss, nn.kl_div, { log_probs, probabilities }, { reduction = "sum" })

local layer = nn.CrossEntropyLoss({ reduction = "sum" })
assert(layer:train() == layer and layer:eval() == layer)
local copied = nn.CrossEntropyLoss()
assert(copied:load_state_dict(layer:state_dict()) == copied)
check.fails("options must be a table", function() nn.MSELoss("mean") end)
check.fails("unknown regression loss option", function()
    nn.MSELoss({ typo = true })(prediction, target):backward()
end)
print("PASS " .. device .. " criterion modules for cross-entropy, regression, BCE, and KL losses")
