local sm = require("snowmoon")
local shakespeare = require("examples.tiny_gpt.shakespeare_data")
local training = require("examples.tiny_gpt.shakespeare_char_training")
local ffi = require("ffi")

local corpus = arg[1] or "build/tiny-shakespeare.txt"
local steps = assert(tonumber(arg[2] or "5000"), "expected update count")
local device = arg[3] or "cuda"
local microbatch = assert(tonumber(arg[4] or "4"), "expected microbatch size")
local eval_batches = assert(tonumber(arg[5] or "200"), "expected validation batch count")
local batch = 64
local config = { context = 256, width = 384, heads = 6, layers = 6, dropout = 0.2, seed = 1337 }
assert(steps % 1 == 0 and steps >= 1 and steps <= 5000, "expected 1–5,000 updates")
assert(microbatch % 1 == 0 and microbatch > 0 and batch % microbatch == 0, "microbatch must divide 64")
assert(eval_batches % 1 == 0 and eval_batches > 0, "validation batch count must be positive")

io.stdout:setvbuf("line")
local data = shakespeare(corpus)
local save, resume = arg[6], arg[7]
local interval = tonumber(arg[8] or "250")
assert(interval and interval >= 1 and interval % 1 == 0, "expected positive checkpoint interval")
local dropout = os.getenv("SNOWMOON_CHAR_DROPOUT")
if dropout then config.dropout = assert(tonumber(dropout), "expected dropout probability") end
assert(config.dropout >= 0 and config.dropout < 1, "expected dropout probability in [0, 1)")
local run = training(data, config, device, batch, microbatch)
if resume then run:load(resume, steps) end

ffi.cdef[[
struct sm_char_time { long sec, nsec; };
int clock_gettime(int clock, struct sm_char_time *time);
int cudaProfilerStart(void);
int cudaProfilerStop(void);
]]
local clock = ffi.new("struct sm_char_time[1]")
local clock_id = assert(({ Linux = 1, OSX = 6 })[ffi.os], "unsupported monotonic clock")
local function now()
    assert(ffi.C.clock_gettime(clock_id, clock) == 0, "clock_gettime failed")
    return tonumber(clock[0].sec) + tonumber(clock[0].nsec) / 1e9
end
local cuda = device == "cuda" and require("snowmoon.backend.cuda.runtime").load()
local profile = os.getenv("SNOWMOON_CHAR_PROFILE") == "1"
if profile then assert(cuda and steps - run.step >= 3, "profiling needs three CUDA updates") end
local function sync()
    if cuda then cuda.check(cuda.cudart.cudaDeviceSynchronize(), "finish training updates") end
end

print(("Shakespeare char | %s float32 | %d parameters | %d layers | width %d | context %d | batch %d (%d × %d) | dropout %.2f")
    :format(device, run.parameter_count, config.layers, config.width, config.context, batch, run.accumulation, microbatch, config.dropout))
local function report_validation()
    sync()
    local start = now()
    local loss = run:validation(eval_batches)
    print(("Validation %d | loss %.8f | %.3f s | %d batches of %d"):format(run.step, loss, now() - start, eval_batches, batch))
end

report_validation()
local elapsed, start_step = 0, run.step
for step = start_step + 1, steps do
    -- Capture the second update after kernels and optimizer state have warmed up.
    if profile and step == start_step + 2 then
        cuda.check(cuda.cudart.cudaProfilerStart(), "start Shakespeare profile")
    end
    local start = now()
    local mean, norm, lr = run:update()
    sync()
    elapsed = elapsed + now() - start
    if profile and step == start_step + 2 then
        cuda.check(cuda.cudart.cudaProfilerStop(), "stop Shakespeare profile")
    end
    if step == start_step + 1 or step % 10 == 0 or step == steps or os.getenv("SNOWMOON_CHAR_REPORT_EACH") then
        print(("Step %d/%d | train %.8f | grad norm %.7f | lr %.8g"):format(step, steps, mean, norm, lr))
    end
    if save and (step % interval == 0 or step == steps) then run:save(save) end
    if step % 250 == 0 or step == steps then report_validation() end
end
local tokens = (steps - start_step) * batch * config.context
local memory = cuda and sm.memory.stats()
print(("Training | %d tokens | %.3f s | %.1f tokens/s | peak allocated %d bytes | peak reserved %d bytes")
    :format(tokens, elapsed, tokens / elapsed, memory and memory.peak_allocated_bytes or 0,
        memory and memory.peak_reserved_bytes or 0))
