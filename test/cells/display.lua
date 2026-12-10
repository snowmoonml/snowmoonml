snowmoon.display("application/json", [[{"kind":"line","values":[3,2,1]}]])

local pixel =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAACklEQVR4nGNgAAIAAAUAAQottAAAAABJRU5ErkJggg=="
snowmoon.display("image/png", pixel)

snowmoon.plot({ 3, 2.5, 1 }, "Training loss")
snowmoon.plot({ 5, 5 })
snowmoon.plot({ -1.79e308, 0, 1.79e308 })
assert(not pcall(snowmoon.plot, { 1, "2" }))
assert(not pcall(snowmoon.plot, { 1, math.huge }))
assert(not pcall(snowmoon.plot, { [1] = 1, [3] = 3 }))
assert(not pcall(snowmoon.plot, { 1, 2, units = "loss" }))
assert(not pcall(snowmoon.plot, { 1 }))
