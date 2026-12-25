-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local parameter = sm.tensor({ 1, 2 }, { 2 }, { requires_grad = true })
local optimizer = sm.optim.SGD({ parameter }, { lr = 0.1 })
local events = {}
local step_count = 0
local pre = optimizer:register_step_pre_hook(function(opt, context)
    assert(opt == optimizer and type(context.active_count) == "number" and context.active_count == 1)
    events[#events + 1] = "pre"
    assert(math.abs(parameter:get(1) - 1) < 1e-6)
end)
local post = optimizer:register_step_post_hook(function(opt, context)
    assert(opt == optimizer and context.active_count == 1)
    events[#events + 1] = "post"
    step_count = step_count + 1
    if step_count == 1 then assert(math.abs(parameter:get(1) - 0.8) < 1e-6) end
end)
local loss = sm.sum(parameter * 2)
loss:backward()
optimizer:step()
assert(#events == 2 and events[1] == "pre" and events[2] == "post")
check.tensor(parameter, { 2 }, { 0.8, 1.8 }, 1e-6)
pre:remove()
optimizer:zero_grad()
parameter:sum():backward()
optimizer:step()
assert(#events == 3 and events[3] == "post")
post:remove()
optimizer:zero_grad()
parameter:sum():backward()
optimizer:step()
assert(#events == 3)
check.fails("step pre hook must be a function", function()
    optimizer:register_step_pre_hook("bad")
end)
check.fails("step post hook must be a function", function()
    optimizer:register_step_post_hook(nil)
end)
print("PASS optimizer register_step_pre_hook/post_hook, context, removal, validation")

local hook_parameter = sm.tensor({ 1, 2 }, { 2 }, { requires_grad = true })
local hook_opt = sm.optim.AdamW({ hook_parameter }, { lr = 0.1 })
local state_events = {}
local sd_pre = hook_opt:register_state_dict_pre_hook(function(opt, data)
    assert(opt == hook_opt and data.kind == "AdamW")
    state_events[#state_events + 1] = "sd_pre"
    data.injected = true
end)
local sd_post = hook_opt:register_state_dict_post_hook(function(opt, data)
    assert(opt == hook_opt and data.injected == true)
    state_events[#state_events + 1] = "sd_post"
end)
local load_pre = hook_opt:register_load_state_dict_pre_hook(function(opt, data)
    assert(opt == hook_opt and data.kind == "AdamW")
    state_events[#state_events + 1] = "load_pre"
end)
local load_post = hook_opt:register_load_state_dict_post_hook(function(opt, data)
    assert(opt == hook_opt and data.kind == "AdamW")
    state_events[#state_events + 1] = "load_post"
end)
hook_parameter:sum():backward()
hook_opt:step()
local saved = hook_opt:state_dict()
assert(saved.injected == true)
assert(#state_events == 2 and state_events[1] == "sd_pre" and state_events[2] == "sd_post")
hook_opt:zero_grad()
hook_opt:load_state_dict(saved)
assert(#state_events == 4 and state_events[3] == "load_pre" and state_events[4] == "load_post")
local removed_state = {}
for _, handle in ipairs({ sd_pre, sd_post, load_pre, load_post }) do handle:remove() end
hook_opt:state_dict()
hook_opt:load_state_dict(saved)
assert(#state_events == 4)
check.fails("state_dict pre hook must be a function", function()
    hook_opt:register_state_dict_pre_hook("bad")
end)
check.fails("load_state_dict post hook must be a function", function()
    hook_opt:register_load_state_dict_post_hook(nil)
end)
print("PASS optimizer state_dict/load_state_dict hooks, handles, validation")
