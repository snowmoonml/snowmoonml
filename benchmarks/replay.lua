-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local replay = {}

function replay.fail(workload, problem)
    local first = 0
    while arg[first - 1] do first = first - 1 end
    local words = {}
    for i = first, #arg do
        words[#words + 1] = "'" .. arg[i]:gsub("'", "'\\''") .. "'"
    end
    io.stdout:flush()
    io.stderr:write("FAIL ", workload, " | ", tostring(problem), "\n",
        "Replay from the engine checkout with the same environment\n", table.concat(words, " "), "\n")
    os.exit(1)
end

return replay
