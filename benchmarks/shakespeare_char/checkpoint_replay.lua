-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local clock = require("benchmarks.clock")
local settings = require("examples.run_settings")
local training = require("examples.tiny_gpt.shakespeare_char_training")
local data_from = require("examples.tiny_gpt.shakespeare_data")

local mode, corpus, directory = arg[1], arg[2], arg[3]
local context = tonumber(arg[4] or "256")
local audit_batches = arg[5] == "--audit-batches"
assert(mode == "full" or mode == "repeat" or mode == "first" or mode == "resumed" or mode == "sweep",
    "invalid replay mode")
assert(corpus and directory, "expected corpus and output directory")
assert(context == 256 or context == 512 or context == 1024, "expected context 256, 512, or 1024")
assert(not arg[5] or (audit_batches and mode == "full"), "batch auditing requires a full run")
io.stdout:setvbuf("line")

local split, last = 98, 102
local data = data_from(corpus)
local config = { layers = 6, width = 384, heads = 6, context = context, dropout = 0.2, seed = 1337,
    matmul_precision = "bfloat16", attention_kernel = "tiled" }
local run = training(data, config, "cuda", 64, 8)
local embedded = settings.encode { format = 1, recipe = run.recipe }

local api = require("snowmoon.backend.cuda.runtime").load()
local function sync()
    api.check(api.cudart.cudaDeviceSynchronize(), "checkpoint replay synchronization")
end

local function memory_report(phase)
    local stats = sm.memory.stats()
    print(("%s | %s | allocated_mib %.2f | reserved_mib %.2f | peak_allocated_mib %.2f | peak_reserved_mib %.2f | pressure_retries %d")
        :format(mode, phase, stats.allocated_bytes / 2^20, stats.reserved_bytes / 2^20,
            stats.peak_allocated_bytes / 2^20, stats.peak_reserved_bytes / 2^20, stats.pressure_retries))
end

if mode == "sweep" then
    local warmup, measured = 4, 12
    for _ = 1, warmup do run:update() end
    sync()
    local start = clock()
    for _ = 1, measured do run:update() end
    sync()
    local elapsed = clock() - start
    print(("sweep | context %d | updates %d | ms_per_update %.2f | tokens_per_sec %.0f")
        :format(context, measured, elapsed / measured, measured * 64 * context * 1000 / elapsed))
    memory_report("after updates")
    return
end

if mode == "resumed" then
    sync()
    local start = clock()
    run:load(directory .. "/first.chk", last, embedded)
    sync()
    print(("%s | load_ms %.2f"):format(mode, clock() - start))
    assert(run.step == split, "checkpoint is at the wrong update")
    memory_report("after load")
end

local trace = assert(io.open(directory .. "/" .. mode .. ".trace", "wb"))
local seen, batch, record = {}, {}, false
local function token_bytes(value)
    local host = value:to("cpu"):reshape({ value:numel() })
    local tokens = {}
    for i = 1, host:numel() do tokens[i] = string.char(host:get(i)) end
    return table.concat(tokens)
end

local function observe(inputs, targets)
    local bytes = token_bytes(inputs)
    if audit_batches then batch[#batch + 1] = bytes end
    if record then assert(trace:write(bytes, token_bytes(targets))) end
end

local final = mode == "first" and split or last
local start = clock()
for update = run.step + 1, final do
    record = update > split
    local loss, norm, lr = run:update((record or audit_batches) and observe or nil)
    if audit_batches then
        local key = table.concat(batch)
        assert(#key == 64 * context and not seen[key], "repeated or incomplete batch at update " .. update)
        seen[key], batch = true, {}
    end
    if update > split then
        assert(trace:write(("%d %a %a %a\n"):format(update, loss, norm, lr)))
        print(("%s | update %d | loss %.8f | lr %.8g"):format(mode, update, loss, lr))
    elseif update % 25 == 0 or update == split then
        print(("%s | update %d | loss %.8f"):format(mode, update, loss))
    end
end
if audit_batches then print(("%s | distinct batches %d"):format(mode, final)) end
sync()
print(("%s | train_ms %.2f | parameters %d"):format(mode, clock() - start, run.parameter_count))
memory_report("after updates")

if final == last then
    local loss = run:validation(1)
    assert(trace:write(("validation %a\n"):format(loss)))
    print(("%s | validation %.8f"):format(mode, loss))
end
assert(trace:close())

local path = directory .. "/" .. mode .. ".chk"
sync()
start = clock()
run:save(path, nil, false, embedded)
sync()
local elapsed = clock() - start
local file = assert(io.open(path, "rb"))
local size = assert(file:seek("end"))
assert(file:close())
print(("%s | save_ms %.2f | checkpoint_bytes %d"):format(mode, elapsed, size))
memory_report("after save")
