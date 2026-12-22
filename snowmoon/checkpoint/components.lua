-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")
local tape = require("snowmoon.autograd.tape")
local codec = require("snowmoon.checkpoint.codec")

local components_io = {}

local function binding_names(components)
    assert(type(components) == "table" and not getmetatable(components), "expected a checkpoint component map")
    local names, buffers, borrowed, named_parameters, bindings = {}, {}, {}, {}, {}
    local parameter_paths = {}
    local function claim_storage(value, name)
        local state = tensor.state(value)
        local first = buffers[state.buffer]
        assert(not first, "checkpoint tensor components share storage: " .. tostring(first) .. " and " .. name)
        buffers[state.buffer] = name
    end
    for name, component in pairs(components) do
        assert(type(name) == "string" and name:match("^[%w_][%w_.-]*$"), "invalid checkpoint component name")
        if tensor.state(component) then
            claim_storage(component, name)
        else
            assert(type(component) == "table" and type(component.state_dict) == "function"
                and type(component.prepare_load_state_dict) == "function", "invalid checkpoint component: " .. name)
            if component._checkpoint_state_dict then
                local values = component:_checkpoint_state_dict()
                for path, value in pairs(values) do claim_storage(value, name .. "." .. path) end
                borrowed[name] = values
                for path, parameter in component:named_parameters() do
                    local full_name = name .. "." .. path
                    assert(not parameter_paths[full_name], "duplicate checkpoint parameter path: " .. full_name)
                    parameter_paths[full_name], named_parameters[parameter] = true, full_name
                end
            end
        end
        names[#names + 1] = name
        bindings[name] = component
    end
    assert(#names > 0, "declare at least one checkpoint component")
    table.sort(names)
    for _, name in ipairs(names) do
        local component = components[name]
        if not tensor.state(component) and component._checkpoint_optimizer then
            bindings[name] = component:_checkpoint_optimizer(named_parameters)
        end
    end
    return names, borrowed, bindings
end

function components_io.snapshot(components)
    local names, borrowed, bindings = binding_names(components)
    return tape.no_grad(function()
        local contents = {}
        for _, name in ipairs(names) do
            local component = bindings[name]
            if tensor.state(component) then
                contents[name] = component
            else
                local state = borrowed[name] or component:state_dict()
                assert(type(state) == "table" and not getmetatable(state), "expected plain state table for " .. name)
                contents[name] = state
            end
        end
        return contents
    end)
end

function components_io.write(file, snapshot)
    tape.no_grad(codec.write, file, snapshot)
end

local function prepare(component, saved)
    local target = tensor.state(component)
    if not target then
        assert(type(saved) == "table" and not getmetatable(saved), "expected component state table")
        local commit = component:prepare_load_state_dict(saved)
        assert(type(commit) == "function", "component must return a restore function")
        return commit
    end
    local source = tensor.state(saved)
    assert(source and source.buffer.dtype == target.buffer.dtype and layout.same_shape(source.shape, target.shape),
        "checkpoint tensor shape or dtype mismatch")
    tensor.assert_writable(target)
    tape.assert_writes_allowed(component)
    local restored = target.buffer.device == "cpu" and saved or saved:to(target.buffer.device)
    return function() component:copy_(restored) end
end

function components_io.restore(components, saved)
    local names, _, bindings = binding_names(components)
    assert(type(saved) == "table" and not getmetatable(saved), "invalid checkpoint component map")
    tape.no_grad(function()
        local failures, commits, unexpected = {}, {}, {}
        for name in pairs(saved) do
            if not components[name] then unexpected[#unexpected + 1] = tostring(name) end
        end
        table.sort(unexpected)
        for _, name in ipairs(unexpected) do failures[#failures + 1] = "unexpected component " .. name end
        for _, name in ipairs(names) do
            if saved[name] == nil then
                failures[#failures + 1] = "missing component " .. name
            else
                local ok, result = pcall(prepare, bindings[name], saved[name])
                if ok then
                    commits[#commits + 1] = result
                else
                    failures[#failures + 1] = name .. ": " .. tostring(result)
                end
            end
        end
        assert(#failures == 0, "checkpoint is incompatible:\n" .. table.concat(failures, "\n"))
        for _, commit in ipairs(commits) do commit() end
    end)
end

return components_io
