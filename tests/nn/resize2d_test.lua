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
    local compiled_bilinear = sm.jit(function(x) return resize(x, { 3, 4 }, { align_corners = true }) end)
    local eager_bilinear = resize(image:detach(), { 3, 4 }, { align_corners = true })
    check.tensor(compiled_bilinear(image:detach()), eager_bilinear:shape(),
        eager_bilinear:to_table({ flat = true }), 0)
    local compiled_nearest = sm.jit(function(x) return resize(x, { 3, 4 }, { mode = "nearest" }) end)
    local eager_nearest = resize(image:detach(), { 3, 4 }, { mode = "nearest" })
    check.tensor(compiled_nearest(image:detach()), eager_nearest:shape(),
        eager_nearest:to_table({ flat = true }), 0)
    check.gradient(compiled_bilinear, { image:detach() })
    local batch = image:detach():reshape({ 1, 2, 2, 1 }):expand({ 2, 2, 2, 1 })
    local mapped_bilinear = sm.vmap(function(sample)
        return resize(sample, { 3, 4 }, { align_corners = true })
    end)(batch)
    local expected_bilinear = resize(image:detach(), { 3, 4 }, { align_corners = true }):expand({ 2, 3, 4, 1 })
    assert((mapped_bilinear - expected_bilinear):abs():max():get() <= 2e-5)
    local mapped_nearest = sm.vmap(function(sample)
        return resize(sample, { 3, 4 }, { mode = "nearest" })
    end)(batch)
    local expected_nearest = resize(image:detach(), { 3, 4 }, { mode = "nearest" }):expand({ 2, 3, 4, 1 })
    assert((mapped_nearest - expected_nearest):abs():max():get() == 0)
    check.gradient(function(sample) return resize(sample, { 3, 4 }, { align_corners = true }) end,
        { image:detach() })
    check.fails("bilinear resize2d requires", function() resize(mask, { 2, 2 }) end)
    check.fails("invalid resize2d size", function() resize(image, { 2, 0 }) end)
    check.fails("align_corners", function() resize(mask, { 2, 2 }, { mode = "nearest", align_corners = true }) end)
    do
        local generator = sm.random.generator(41)
        local point = sm.randn({ 1, 2, 2, 1 }, generator, options)
        local direction = sm.randn({ 1, 2, 2, 1 }, generator, options)
        local weights = sm.randn({ 1, 3, 3, 1 }, generator, options)
        for _, mode in ipairs({ { mode = "bilinear", align_corners = false }, { mode = "nearest" } }) do
            local function output(value) return resize(value, { 3, 3 }, mode) end
            local function loss(value) return (output(value) * weights):sum() end
            local _, tangent = sm.jvp(loss, { point }, { direction })
            local eps = 1e-3
            local plus = sm.no_grad(function() return loss(point + direction * eps):get() end)
            local minus = sm.no_grad(function() return loss(point - direction * eps):get() end)
            local numeric = (plus - minus) / (2 * eps)
            assert(math.abs(tangent:get() - numeric) <= 2e-3 * math.max(1, math.abs(numeric)))
            local first = sm.grad(loss)
            local reverse = sm.grad(function(value)
                return (first(value) * direction):sum()
            end)(point)
            local _, mixed = sm.jvp(first, { point }, { direction })
            local tolerance = device == "cuda" and 2e-4 or 2e-5
            assert((reverse - mixed):abs():max():get() <= tolerance)
        end
    end
    do
        local image64 = sm.tensor({ 1, 2, 3, 4 }, { 2, 2, 1 },
            { device = device, dtype = "float64" }):requires_grad_()
        local pixels64 = resize(image64, { 3, 3 })
        assert(pixels64:dtype() == "float64")
        check.tensor(pixels64:to("cpu"), { 3, 3, 1 }, { 1, 1.5, 2, 2, 2.5, 3, 3, 3.5, 4 }, 1e-12)
        pixels64:sum():backward()
        check.tensor(image64.grad:to("cpu"), { 2, 2, 1 }, { 2.25, 2.25, 2.25, 2.25 }, 1e-12)
        local compiled64 = sm.jit(function(x) return resize(x, { 3, 3 }, { align_corners = true }) end)
        local eager64 = resize(image64:detach(), { 3, 3 }, { align_corners = true })
        local jitted64 = compiled64(image64:detach())
        assert(jitted64:dtype() == "float64")
        check.tensor(jitted64:to("cpu"), eager64:shape(), eager64:to_table({ flat = true }), 1e-12)
        local mapped64 = sm.vmap(function(sample)
            return resize(sample, { 3, 4 }, { align_corners = true })
        end)(image64:detach():reshape({ 1, 2, 2, 1 }):expand({ 2, 2, 2, 1 }))
        assert(mapped64:dtype() == "float64")
        local expected64 = resize(image64:detach(), { 3, 4 }, { align_corners = true })
            :expand({ 2, 3, 4, 1 })
        assert((mapped64 - expected64):abs():max():get() <= 1e-12)
        local nearest64 = resize(image64:detach(), { 3, 4 }, { mode = "nearest" })
        assert(nearest64:dtype() == "float64")
    end
    print("PASS " .. device .. " resize2d coordinate conventions, label masks, views, and gradients")
end
