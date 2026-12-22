-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local function read_losses(path)
    local losses = {}
    for line in io.lines(path) do
        local step, loss = line:match("^Validation (%d+) | loss (%S+)")
        local phase = "validation"
        if not step then
            step, loss = line:match("^Step (%d+)/%d+ | train (%S+)")
            phase = "training"
        end
        if step then
            local key = phase .. " " .. step
            local value = tonumber(loss)
            assert(not losses[key] and value and math.abs(value) < math.huge, "invalid loss for " .. key)
            losses[key] = value
        end
    end
    return losses
end

local reference, candidate = read_losses(arg[1]), read_losses(arg[2])
local steps = tonumber(arg[3] or "4")
assert(steps == 0 or steps == 4 or steps == 8 or steps == 32 or steps == 128 or steps == 250, "unexpected matched update count")
local cross_engine = arg[4] == "libtorch"
local sdpa = arg[4] == "libtorch-sdpa"
local flash_repeat = arg[4] == "flash-repeat"
local fp32_validation = arg[4] == "fp32-validation"
local attention_delta = arg[4] == "attention-delta"
local attention_online = arg[4] == "attention-online"
local fusion = steps == 32 and not cross_engine and not sdpa and not flash_repeat and not fp32_validation and not attention_delta
local reference_name, candidate_name = fusion and "Eager" or "LibTorch", fusion and "Fused" or "Snowmoon"
local index_checks = arg[4] == "index-checks"
local flash_bridge = arg[4] == "flash-bridge"
local tiled = arg[4] == "tiled-attention"
if sdpa then
    reference_name, candidate_name = "LibTorch FlashAttention SDPA", "Snowmoon tiled"
elseif flash_repeat then
    reference_name, candidate_name = "LibTorch FlashAttention reference", "LibTorch FlashAttention repeat"
elseif fp32_validation then
    reference_name, candidate_name = "Generic FP32 validation", "Fused FP32 validation"
elseif attention_delta then
    reference_name, candidate_name = "Direct attention row sum", "Corrected attention row sum"
elseif attention_online then
    reference_name, candidate_name = "Two-pass attention", "Compensated online attention"
elseif flash_bridge or tiled then
    reference_name, candidate_name = "Snowmoon eager", tiled and "Native tiled" or "Flash bridge"
elseif index_checks then
    reference_name, candidate_name = "Device checks", "Host checks"
elseif steps == 128 and not cross_engine then
    reference_name, candidate_name = "FP32", "BF16"
end
local maximum, largest = 0, nil
local function compare(key, report)
    assert(reference[key] and candidate[key], "missing loss for " .. key)
    local delta = math.abs(reference[key] - candidate[key])
    if report then
        print(("%s | %s %.8f | %s %.8f | absolute delta %.8g")
            :format(key, reference_name, reference[key], candidate_name, candidate[key], delta))
    end
    if delta > maximum then maximum, largest = delta, key end
    return delta
end
local initial_delta = compare("validation 0", true)
for step = 1, steps do compare("training " .. step, steps == 4 or step == 1 or step % 50 == 0) end
local validation_delta = steps > 0 and compare("validation " .. steps, true) or initial_delta
local location = largest and (" at " .. largest) or ""
if flash_repeat then
    print(("Observed LibTorch repeat | maximum absolute delta %.8g nats%s"):format(maximum, location))
    return
end
local longer_run = not index_checks and (steps >= 128 or (cross_engine and steps == 32))
local strict_training = tiled or sdpa or attention_online or (attention_delta and steps >= 128)
local tolerance = strict_training and 0.005 or flash_bridge and 0.01 or longer_run and (cross_engine and 0.03 or 0.02) or 2e-4
local validation_tolerance = strict_training and 0.002 or flash_bridge and 0.005 or longer_run and 0.01 or 2e-4
assert(maximum <= tolerance and validation_delta <= validation_tolerance,
    ("matched losses differ | maximum delta %.8g nats at %s"):format(maximum, largest or "none"))
print(("PASS matched six-layer losses | maximum absolute delta %.8g nats%s"):format(maximum, location))
