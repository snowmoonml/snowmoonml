-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    local options = { device = device }
    local image = sm.tensor({ 1, 2, 3, 4 }, { 2, 2, 1 }, options):requires_grad_()
    local resize = sm.nn.resize2d
    local pixels = resize(image, { 3, 3 })
    check.tensor(pixels:to("cpu"), { 3, 3, 1 }, { 1, 1.5, 2, 2, 2.5, 3, 3, 3.5, 4 }, 1e-6)
    pixels:sum():backward()
    check.tensor(image.grad:to("cpu"), { 2, 2, 1 }, { 2.25, 2.25, 2.25, 2.25 }, 1e-6)
    check.tensor(resize(image, { 1, 1 }):to("cpu"), { 1, 1, 1 }, { 2.5 })
    check.tensor(resize(image, { 1, 1 }, { align_corners = true }):to("cpu"), { 1, 1, 1 }, { 1 })

    local mask = sm.tensor({ false, true }, { 1, 2, 1 }, { device = device, dtype = "bool" })
    local grown = resize(mask, { 2, 3 }, { mode = "nearest" })
    assert(grown:dtype() == "bool")
    check.tensor(grown:to("cpu"), { 2, 3, 1 }, { false, true, true, false, true, true })
    check.tensor(resize(sm.zeros({ 0, 2, 2, 1 }, options), { 3, 4 }):to("cpu"), { 0, 3, 4, 1 }, {})
    local narrow = resize(image:detach():cast("bfloat16"):transpose(1, 2), { 4, 2 })
    assert(narrow:dtype() == "bfloat16")
    check.tensor(narrow:to("cpu"), { 4, 2, 1 }, { 1, 3, 1.25, 3.25, 1.75, 3.75, 2, 4 })
    check.gradient(function(x) return resize(x:transpose(1, 2), { 3, 4 }, { align_corners = true }) end,
        { image:detach() })
    check.fails("bilinear resize2d requires", function() resize(mask, { 2, 2 }) end)
    check.fails("invalid resize2d size", function() resize(image, { 2, 0 }) end)
    check.fails("align_corners", function() resize(mask, { 2, 2 }, { mode = "nearest", align_corners = true }) end)
    print("PASS " .. device .. " resize2d coordinate conventions, label masks, views, and gradients")
end
