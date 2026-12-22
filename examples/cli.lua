-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return function(command, help, positional, named_only, switches)
    local function fail(message)
        io.stderr:write(command, ": ", message, "\nUse --help to see available options.\n")
        os.exit(2)
    end

    local function read(args)
        local options = {}
        if args[1] and args[1]:sub(1, 1) ~= "-" then
            -- Existing benchmark commands supply positional arguments.
            for index, name in ipairs(positional) do options[name] = args[index] end
            return options, true
        end

        local known = {}
        for _, name in ipairs(positional) do known[name] = true end
        for _, name in ipairs(named_only or {}) do known[name] = true end
        local index = 1
        while index <= #args do
            local flag = args[index]
            if flag == "-h" or flag == "--help" then
                io.write(help)
                os.exit(0)
            end
            local name, value = flag:match("^%-%-([%w-]+)=(.*)$")
            name = name or flag:match("^%-%-([%w-]+)$")
            local switch = switches and switches[name]
            if not known[name] and not switch then fail("unknown option " .. flag) end
            if options[name] ~= nil then fail("duplicate option --" .. name) end
            if switch then
                if value ~= nil then fail("--" .. name .. " takes no value") end
                value = true
            elseif value == nil then
                index = index + 1
                value = args[index]
                if not value or value == "-h" or value:sub(1, 2) == "--" then
                    fail("--" .. name .. " needs a value")
                end
            end
            if value == "" then fail("--" .. name .. " needs a value") end
            options[name] = value
            index = index + 1
        end
        return options, false
    end

    local function integer(options, name, default, maximum)
        local value = default
        if options[name] then value = tonumber(options[name]) end
        if not value or value % 1 ~= 0 or value < 1 or (maximum and value > maximum) then
            fail("--" .. name .. (maximum and (" must be an integer from 1 to " .. maximum)
                or " must be a positive integer"))
        end
        return value
    end

    local function device(value, default)
        value = value or default
        if value ~= "cpu" and value ~= "cuda" then fail("--device must be cpu or cuda") end
        return value
    end

    return { read = read, fail = fail, integer = integer, device = device }
end
