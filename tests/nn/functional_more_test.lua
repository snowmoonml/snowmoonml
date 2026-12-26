-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

-- conv3d functional
local x3 = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 })
local w3 = sm.tensor({ 2 }, { 1, 1, 1, 1, 1 })
local b3 = sm.tensor({ 0.5 }, { 1 })
check.tensor(sm.nn.conv3d(x3, w3, b3), { 1, 2, 2, 2, 1 },
    { 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5, 16.5 }, 0)
check.fails("weight has invalid rank", function() sm.nn.conv3d(x3, sm.tensor({ 1 }, { 1, 1 })) end)

-- conv_transpose1d functional
local t1 = sm.tensor({ 1, 2, 3 }, { 1, 3, 1 })
local tw1 = sm.tensor({ 2 }, { 1, 1, 1 })
local tb1 = sm.tensor({ -1 }, { 1 })
check.tensor(sm.nn.conv_transpose1d(t1, tw1, tb1), { 1, 3, 1 }, { 1, 3, 5 }, 0)
local t1s = sm.nn.conv_transpose1d(t1, sm.tensor({ 1, 1 }, { 1, 2, 1 }), nil, { stride = 2 })
check.tensor(t1s, { 1, 6, 1 }, { 1, 1, 2, 2, 3, 3 }, 0)
check.fails("unknown conv_transpose1d option", function()
    sm.nn.conv_transpose1d(t1, tw1, nil, { extra = 1 })
end)

-- conv_transpose2d functional
local t2 = sm.tensor({ 1, 2, 3, 4 }, { 1, 2, 2, 1 })
local tw2 = sm.tensor({ 2 }, { 1, 1, 1, 1 })
local tb2 = sm.tensor({ 1 }, { 1 })
check.tensor(sm.nn.conv_transpose2d(t2, tw2, tb2), { 1, 2, 2, 1 }, { 3, 5, 7, 9 }, 0)
local t2g = sm.nn.conv_transpose2d(sm.ones({ 1, 2, 2, 2 }), sm.tensor({ 2, 2 }, { 2, 1, 1, 1 }), nil, { groups = 2 })
assert(t2g:shape()[4] == 2 and t2g:shape()[1] == 1 and t2g:sum():get() == 16)
check.fails("weight has invalid rank", function() sm.nn.conv_transpose2d(t2, sm.tensor({ 1 }, { 1 })) end)

-- embedding functional
local ew = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 })
local ids = sm.indices({ 1, 2, 1 }, { 3 })
check.tensor(sm.nn.embedding(ids, ew), { 3, 2 }, { 1, 2, 3, 4, 1, 2 }, 0)
local padded_ids = sm.indices({ 0, 2, 3 }, { 3 })
check.tensor(sm.nn.embedding(padded_ids, ew, { padding_index = 0 }), { 3, 2 }, { 0, 0, 3, 4, 5, 6 }, 0)
local ebf = sm.nn.embedding(ids, ew:cast("bfloat16"))
assert(ebf:dtype() == "bfloat16" and ebf:isfinite():all():get())
local eg = sm.grad(function(weight)
    return sm.nn.embedding(ids, weight):sum()
end)(ew)
assert(eg:shape()[1] == 3 and eg:shape()[2] == 2)
check.fails("unknown embedding option", function() sm.nn.embedding(ids, ew, { extra = 1 }) end)
check.fails("padding_index must be 0", function() sm.nn.embedding(ids, ew, { padding_index = 1 }) end)
check.fails("weight must have shape", function() sm.nn.embedding(ids, sm.tensor({ 1, 2, 3 }, { 3 })) end)
local compiled_embedding = sm.jit(function(values, weight)
    return sm.nn.embedding(values, weight)
end)
check.tensor(compiled_embedding(ids, ew), { 3, 2 }, { 1, 2, 3, 4, 1, 2 }, 0)
local embedding_batch = sm.indices({ 1, 2, 1, 2, 1, 2 }, { 2, 3 })
local mapped_embedding = sm.vmap(function(values)
    return sm.nn.embedding(values, ew)
end)(embedding_batch)
check.tensor(mapped_embedding, { 2, 3, 2 }, { 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4 }, 0)
check.fails("indices must be int32 or int64", function()
    sm.nn.embedding(sm.tensor({ 1, 2 }, { 2 }, { dtype = "float32" }), ew)
end)

print("PASS functional conv3d, transposed convolutions, and embedding")
