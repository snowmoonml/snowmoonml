-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

io.stdout:setvbuf("line")
print("Quality start epoch " .. os.time())
for line in io.lines() do
    print(("%d %s"):format(os.time(), line))
end
print("Quality end epoch " .. os.time())
