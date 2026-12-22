-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local directory, destination = assert(arg[1]), assert(arg[2])
local modes = arg[3] == "device" and { "threaded", "device" } or { "lua", "native", "threaded" }

local function read(path, header, columns, allow_empty)
    local file = assert(io.open(directory .. "/" .. path, "r"))
    assert(file:read("*l") == header, "unexpected columns in " .. path)
    local rows = {}
    for line in file:lines() do
        local row = {}
        for field in (line .. "\t"):gmatch("(.-)\t") do row[#row + 1] = field end
        assert(#row == columns and tonumber(row[1]), "invalid row in " .. path)
        rows[#rows + 1] = row
    end
    assert(file:close())
    assert(allow_empty or #rows > 0, "no timings in " .. path)
    return rows
end

local report = assert(io.open(destination, "w"))
assert(report:write("configuration\ttrial\tstep_ms\tctc_host_ms\tctc_loss_phase_ms\tencoder_ms\tother_backward_ms\tadamw_ms\tloss\n"))
for _, mode in ipairs(modes) do
    local trial = 0
    for repeat_index = 1, 2 do
        local prefix = mode .. "-" .. repeat_index
        local whole = read(prefix .. "-step.tsv", "trial\tstep_ms\tloss", 3)
        local stages = read(prefix .. "-stages.tsv",
            "trial\tencoder_forward\tctc_forward\tctc_backward\tother_backward\tadamw\tstep\tloss", 8)
        local kernels = read(prefix .. "-kernels.tsv", "trial\tphase\toperation\tcalls\ttotal_ms", 5, mode == "device")
        local host = {}
        for _, row in ipairs(kernels) do
            if row[2] == "loss" and row[3] == "ctc_loss" then
                local index = tonumber(row[1])
                assert(not host[index] and tonumber(row[4]) == 1)
                host[index] = assert(tonumber(row[5]))
            end
        end
        assert(#whole == #stages and (#whole == #host or (mode == "device" and #host == 0)),
            "timing reports are incomplete for " .. prefix)
        for index, step in ipairs(whole) do
            local phase = stages[index]
            assert(tonumber(step[1]) == index and step[1] == phase[1] and step[3] == phase[8],
                "profile and whole-step samples differ in " .. prefix)
            trial = trial + 1
            local host_total = (host[index] or 0) + assert(tonumber(phase[4]))
            assert(report:write(('%s\t%d\t%s\t%.6f\t%s\t%s\t%s\t%s\t%s\n')
                :format(mode, trial, step[2], host_total, phase[3], phase[2], phase[5], phase[6], step[3])))
        end
    end
end
assert(report:close())
