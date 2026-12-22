-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local target, interval, tokens_per_update = 1750, 250, 64 * 256

local function read_trial(path)
    local losses, val_seconds = {}, 0
    local train_tokens, train_seconds
    for line in io.lines(path) do
        local step, loss, duration, batches, batch = line:match(
            "^Validation (%d+) | loss (%S+) | (%S+) s | (%d+) batches of (%d+)$")
        if step then
            step, loss, duration = tonumber(step), tonumber(loss), tonumber(duration)
            assert(loss and loss >= 0 and loss < math.huge and duration and duration > 0, "invalid validation in " .. path)
            assert(batches == "200" and batch == "64", "unexpected configured validation size in " .. path)
            losses[step], val_seconds = loss, val_seconds + duration
        end
        local tokens, seconds = line:match("^Training | (%d+) tokens | (%S+) s |")
        if tokens then train_tokens, train_seconds = tonumber(tokens), tonumber(seconds) end
    end

    local best, best_step = math.huge, nil
    for step = 0, target, interval do
        local loss = assert(losses[step], "missing validation update " .. step .. " in " .. path)
        if step > 0 and loss < best then best, best_step = loss, step end
    end
    local throughput = train_tokens == target * tokens_per_update and train_seconds and train_seconds > 0
        and train_tokens / train_seconds or nil
    return { losses = losses, best = best, best_step = best_step, throughput = throughput,
        train_seconds = train_seconds, val_seconds = val_seconds }
end

local fp32, bf16 = read_trial(assert(arg[1])), read_trial(assert(arg[2]))
assert(fp32.losses[0] == bf16.losses[0], "initial FP32 validation differs")
for step = 0, target, interval do
    local a, b = fp32.losses[step], bf16.losses[step]
    print(("Validation comparison %d | FP32 %.8f | BF16 %.8f | BF16 delta %+.8f"):format(step, a, b, b - a))
end
print(("Best validation | FP32 %.8f at %d | BF16 %.8f at %d")
    :format(fp32.best, fp32.best_step, bf16.best, bf16.best_step))
local heldout_delta = bf16.losses[target] - fp32.losses[target]
local best_delta = bf16.best - fp32.best
local within_loss_budget = heldout_delta <= 0.02 and best_delta <= 0.02
print(("%s convergence | final BF16 delta %+.8f | best BF16 delta %+.8f | limit +0.02 nats")
    :format(within_loss_budget and "PASS" or "FAIL", heldout_delta, best_delta))

if fp32.throughput and bf16.throughput then
    local gain = bf16.throughput / fp32.throughput
    print(("%s throughput | FP32 %.1f tokens/s | BF16 %.1f tokens/s | %.4fx | minimum 1.10x")
        :format(gain >= 1.1 and "PASS" or "FAIL", fp32.throughput, bf16.throughput, gain))
    print(("Timed training and validation | FP32 %.3f s | BF16 %.3f s")
        :format(fp32.train_seconds + fp32.val_seconds, bf16.train_seconds + bf16.val_seconds))
else
    print("Throughput gate requires a complete timing record for both trials")
end
