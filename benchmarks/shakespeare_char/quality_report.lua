-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local files = require("snowmoon.core.checkpoint_file")
local codec = require("snowmoon.checkpoint.codec")
local settings = require("examples.run_settings")

assert(#arg == 4 or #arg == 5,
    "usage: quality_report.lua TIMED_LOG BEST_CHECKPOINT EXPECTED_UPDATES TARGET_LOSS [FINAL_CHECKPOINT]")
local log, checkpoint, final_checkpoint = arg[1], arg[2], arg[5]
local updates, target = tonumber(arg[3]), tonumber(arg[4])
local function finite(value, minimum)
    return type(value) == "number" and value >= minimum and value < math.huge
end
local function integer(value, minimum)
    return finite(value, minimum) and value < 2^53 and value % 1 == 0
end
assert(integer(updates, 1), "invalid expected updates")
assert(finite(target, 0) and target > 0, "invalid target loss")

local points, first_time, last_time = {}, nil, nil
local start_epoch, end_epoch
local train_tokens, training_seconds, allocated, reserved
local contract, pending
local cadence, evaluations, batch_size, context, start_update = 250, 200, 64, 256, 0
for line in io.lines(log) do
    local epoch = line:match("^Quality start epoch (%d+)$")
    if epoch then
        assert(not start_epoch and not first_time, "unexpected quality start marker")
        start_epoch = tonumber(epoch)
    end
    epoch = line:match("^Quality end epoch (%d+)$")
    if epoch then
        assert(last_time and not end_epoch, "unexpected quality end marker")
        end_epoch = tonumber(epoch)
    end
    local time, content = line:match("^(%d+) (.*)$")
    if time then
        time = tonumber(time)
        assert(not end_epoch and time >= (last_time or start_epoch or 0), "timestamps moved backwards")
        first_time, last_time = first_time or time, time
        local header = content:match("^Quality run (.+)$")
        local exact_step, exact_loss = content:match("^Quality loss (%d+) (%S+)$")
        local step, loss, seconds, batches, batch = content:match(
            "^Validation (%d+) | loss (%S+) | (%S+) s | (%d+) batches of (%d+)$")
        if header then
            assert(not contract and #points == 0 and not train_tokens, "unexpected quality run header")
            contract = json.decode(header)
            assert(type(contract) == "table" and contract.format == 1 and type(contract.recipe) == "string"
                and contract.recipe:match("^shakespeare%-char%-v1 ") and (contract.device == "cpu" or contract.device == "cuda")
                and integer(contract.start_update, 0) and contract.start_update < updates and contract.final_update == updates
                and integer(contract.validation_every, 1) and integer(contract.validation_batches, 1)
                and integer(contract.batch, 1) and integer(contract.context, 1), "invalid quality run header")
            cadence, evaluations, batch_size, context, start_update = contract.validation_every,
                contract.validation_batches, contract.batch, contract.context, contract.start_update
        elseif step then
            step, loss, seconds = tonumber(step), tonumber(loss), tonumber(seconds)
            local previous = points[#points]
            local expected = previous and math.min((math.floor(previous.step / cadence) + 1) * cadence, updates)
                or start_update
            assert(not pending and not train_tokens and step == expected and (not previous or step > previous.step),
                "unexpected validation cadence or missing exact validation loss")
            assert(finite(loss, 0) and finite(seconds, 0),
                "invalid validation metrics")
            assert(tonumber(batches) == evaluations and tonumber(batch) == batch_size, "unexpected validation budget")
            local point = { step = step, loss = loss, seconds = seconds, time = time }
            points[#points + 1] = point
            if contract then pending = point end
        elseif exact_step then
            exact_step, exact_loss = tonumber(exact_step), tonumber(exact_loss)
            assert(pending and pending.step == exact_step and finite(exact_loss, 0)
                and tonumber(("%.8f"):format(exact_loss)) == pending.loss, "inconsistent exact validation loss")
            pending.loss, pending.time = exact_loss, time
            pending = nil
        elseif content:match("^Training |") then
            assert(not train_tokens and not pending and points[#points] and points[#points].step == updates,
                "unexpected training summary")
            local tokens, elapsed = content:match("^Training | (%d+) tokens | (%S+) s |")
            local used, held = content:match(" | peak allocated (%d+) bytes | peak reserved (%d+) bytes$")
            train_tokens, training_seconds = tonumber(tokens), tonumber(elapsed)
            allocated, reserved = tonumber(used), tonumber(held)
            assert(integer(train_tokens, 1) and train_tokens == (updates - start_update) * batch_size * context
                and finite(training_seconds, 0) and training_seconds > 0, "unexpected training budget")
            if contract or content:find(" | peak ", 1, true) then
                assert(integer(allocated, 0) and integer(reserved, allocated), "invalid allocator peaks")
            end
        end
    end
end
local final = assert(points[#points], "missing validation records")
assert(final.step == updates and training_seconds and not pending, "incomplete training run")
assert(not end_epoch or end_epoch >= last_time, "quality end precedes the last record")
local start, finish = start_epoch or first_time, end_epoch or last_time

local best, reached, validation_seconds = nil, nil, 0
for _, point in ipairs(points) do
    validation_seconds = validation_seconds + point.seconds
    if point.step > 0 then
        if not best or point.loss < best.loss then best = point end
        if not reached and point.loss <= target then reached = point end
    end
end

local function check_checkpoint(path, point, label)
    local training = files.with_file(path, "rb", function(file)
        return codec.read(file, { training = true }).training
    end)
    assert(type(training) == "table" and training.step == point.step, label .. " checkpoint update differs from the log")
    local validation = training.validation
    assert(type(validation) == "table" and validation.batches == evaluations and finite(validation.loss, 0),
        label .. " checkpoint validation metrics are missing or invalid")
    local loss = contract and validation.loss or tonumber(("%.8f"):format(validation.loss))
    assert(loss == point.loss, label .. " checkpoint loss differs from the log")
    if contract then
        local saved = settings.decode(assert(training.settings, "missing checkpoint settings"), path)
        assert(training.recipe == contract.recipe and saved.device == contract.device and saved.context == context
            and saved.batch == batch_size and saved.steps == updates and saved["completed-update"] == point.step
            and saved["validation-batches"] == evaluations and saved["validation-every"] == cadence,
            label .. " checkpoint recipe differs from the log")
    end
end

if contract then
    assert(final_checkpoint, "quality run requires a final checkpoint")
else
    assert(not final_checkpoint, "final checkpoint verification requires a quality run header")
end
check_checkpoint(checkpoint, best, "best")
if contract then check_checkpoint(final_checkpoint, final, "final") end
local result = {
    passed = reached ~= nil,
    target_loss = target,
    target_update = reached and reached.step or json.null,
    target_observed_wall_seconds = reached and (reached.time - start) or json.null,
    observed_wall_seconds = finish - start,
    best_update = best.step,
    best_loss = best.loss,
    final_update = final.step,
    final_loss = final.loss,
    timed_training_seconds = training_seconds,
    timed_validation_seconds = validation_seconds,
    training_tokens = train_tokens,
    active_targets = train_tokens,
    peak_allocated_bytes = allocated,
    peak_reserved_bytes = reserved,
}
if contract then result.run = contract end
print(json.encode(result))
if not reached then os.exit(1) end
