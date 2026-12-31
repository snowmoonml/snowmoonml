-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local directory, context, generated, trials, mode = unpack(arg)
context, generated, trials = tonumber(context), tonumber(generated), tonumber(trials)
assert(directory and context and generated and trials and (not mode or mode == "--packed-only"),
    "expected RESULTS CONTEXT GENERATED TRIALS [--packed-only]")
local gib = 1024 ^ 3

local function median(values)
    table.sort(values)
    local left, right = math.floor((#values + 1) / 2), math.ceil((#values + 1) / 2)
    return (values[left] + values[right]) / 2
end

local function timing(name, optional)
    local path = ("%s/%d-%s.jsonl"):format(directory, context, name)
    local file, err = io.open(path)
    if not file and optional then return end
    assert(file, err)
    local total, ttft, decode, first, last = {}, {}, {}, {}, {}
    local allocated, reserved = 0, 0
    for line in file:lines() do
        local row = json.decode(line)
        if row.trial then
            assert(row.context == context and row.generated == generated and row.trial == #total + 1,
                "mismatched or missing trial in " .. path)
            assert(row.total_ms > 0 and row.ttft_ms > 0 and row.decode_ms > 0, "invalid timing in " .. path)
            total[#total + 1], ttft[#ttft + 1], decode[#decode + 1] = row.total_ms, row.ttft_ms, row.decode_ms
            first[#first + 1], last[#last + 1] = row.first_token, row.last_token
            allocated = math.max(allocated, row.peak_allocated_bytes)
            reserved = math.max(reserved, row.peak_reserved_bytes)
        end
    end
    assert(file:close())
    assert(#total == trials, "incomplete trials in " .. path)
    local median_total = median(total)
    local tpot = median(decode) / (generated - 1)
    return { median_ms = median_total, min_ms = total[1], max_ms = total[#total],
        median_ttft_ms = median(ttft), median_tpot_ms = tpot, decode_tokens_per_second = 1000 / tpot,
        peak_allocated_gib = allocated / gib, peak_reserved_gib = reserved / gib,
        first_tokens = first, last_tokens = last }
end

local function logits(name)
    local file = assert(io.open(directory .. "/" .. name .. ".logits.json"))
    local values = json.decode(file:read("*a"))
    assert(file:close())
    return values
end

local function parity(actual, expected)
    assert(#actual == #expected and #actual > 0, "logit shapes differ")
    local error, norm, a, b = 0, 0, 1, 1
    for i = 1, #actual do
        error = error + (actual[i] - expected[i]) ^ 2
        norm = norm + expected[i] ^ 2
        if actual[i] > actual[a] then a = i end
        if expected[i] > expected[b] then b = i end
    end
    return { relative_l2 = math.sqrt(error / math.max(norm, 1e-24)),
        first_token = a - 1, reference_token = b - 1, greedy_match = a == b }
end

local packed, torch = timing("packed"), timing("torch")
local packed_logits, torch_logits = logits("packed"), logits("torch")
local result = {
    context = context, generated = generated, trials = trials,
    snowmoon_packed = packed, pytorch = torch,
    packed_to_pytorch_latency_ratio = packed.median_ms / torch.median_ms,
    probe_context = 512,
    packed_vs_pytorch = parity(packed_logits, torch_logits),
}
if mode ~= "--packed-only" then
    local separate, separate_logits = timing("separate"), logits("separate")
    result.snowmoon_separate = separate
    result.packing_speedup = separate.median_ms / packed.median_ms
    result.packed_vs_separate = parity(packed_logits, separate_logits)
    result.separate_vs_pytorch = parity(separate_logits, torch_logits)
end
for _, names in ipairs({ { "libtorch", "libtorch" }, { "libtorch-static", "libtorch_static" } }) do
    local file, field = unpack(names)
    local measured = timing(file, true)
    if measured then
        result[field] = measured
        result[field .. "_vs_pytorch"] = parity(logits(file), torch_logits)
    end
end
if os.getenv("SMOLLM_TRACE_TOKENS") == "1" then
    local function sequence(name)
        local path = ("%s/%d-%s.tokens.json"):format(directory, context, name)
        local file = assert(io.open(path))
        local tokens = json.decode(file:read("*a"))
        assert(file:close())
        assert(#tokens == generated, "incomplete token sequence in " .. path)
        return tokens
    end
    local expected = sequence("torch")
    local comparisons = {}
    for _, name in ipairs({ "packed", "separate", "libtorch", "libtorch-static" }) do
        if name == "packed" or (name == "separate" and result.snowmoon_separate)
            or (name == "libtorch" and result.libtorch) or (name == "libtorch-static" and result.libtorch_static) then
            local actual = sequence(name)
            local match = { exact = true, common_prefix = generated }
            for i = 1, generated do
                if actual[i] ~= expected[i] then
                    match = { exact = false, common_prefix = i - 1, first_mismatch = i,
                        token = actual[i], reference_token = expected[i] }
                    break
                end
            end
            comparisons[name] = match
        end
    end
    result.greedy_sequences_vs_pytorch = comparisons
end
print(json.encode(result))
