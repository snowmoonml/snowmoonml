-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Build the benchmark's source list and delegate sandbox transport to Modal's Node SDK.
local ffi = require("ffi")
ffi.cdef[[
int execvp(const char *, char *const []);
char *strerror(int);
]]

local usage = "usage: luajit scripts/modal_benchmark.lua "
    .. "phase0b|stage4|llama|pretrained|pretrained-finetune|pretrained-long [LLAMA_PRECISION] [--dry-run]"
local directory = arg[0]:match("^(.*[/])") or "./"
local workload = arg[1]
local dry_run = arg[#arg] == "--dry-run"
local count = #arg - (dry_run and 1 or 0)
assert(count >= 1 and (count == 1 or (count == 2 and workload == "llama")), usage)

local paths = { "snowmoon.lua", "snowmoon", "benchmarks/clock.lua", "third-party/luajit.commit" }
local function include(...)
    for index = 1, select("#", ...) do paths[#paths + 1] = select(index, ...) end
end

local command
if workload == "phase0b" or workload == "stage4" then
    include("examples/tiny_gpt", "examples/training_checkpoint.lua", "examples/data_fingerprint.lua",
        "tests/reference_gpt.lua", "tests/reference.lua")
    if workload == "phase0b" then
        include("benchmarks/phase0b")
        command = '"$LJ" benchmarks/phase0b/workloads.lua all cuda'
    else
        include("benchmarks/stage4", "benchmarks/phase0b/corpus.txt")
        command = '"$LJ" benchmarks/stage4/workload.lua all cuda'
    end
elseif workload == "llama" then
    local precision = count == 2 and arg[2] or "float32"
    assert(precision == "float32" or precision == "bfloat16" or precision == "bfloat16_activations",
        "precision must be float32, bfloat16, or bfloat16_activations")
    include("benchmarks/stage4/llama.lua", "examples/llama/llama_model.lua")
    command = 'LUA_PATH="./?.lua;./?/init.lua;;" "$LJ" benchmarks/stage4/llama.lua cuda ' .. precision
else
    local suffixes = { pretrained = "", ["pretrained-finetune"] = "_finetune", ["pretrained-long"] = "_long" }
    local suffix = assert(suffixes[workload], usage)
    local script = "benchmarks/stage4/pretrained" .. suffix .. ".lua"
    local reference = "benchmarks/stage4/tinystories" .. suffix .. "_reference.json"
    local model = "build/pretrained/tinystories-1m"
    include("examples/tinystories", script, reference)
    for _, file in ipairs({ "config.json", "vocab.json", "merges.txt", "tokenizer_config.json",
        "special_tokens_map.json", "engine.safetensors" }) do
        include(model .. "/" .. file)
    end
    local tokenizer = model .. "/tokenizer.json"
    local file = io.open(directory .. "../" .. tokenizer, "rb")
    if file then
        file:close()
        include(tokenizer)
    end
    command = ('"$LJ" %s cuda %s %s'):format(script, model, reference)
end

local arguments = { "node", directory .. "modal_probe.cjs", "--paths-only", "--timeout", "200",
    "--command", command }
for _, path in ipairs(paths) do
    arguments[#arguments + 1] = "--path"
    arguments[#arguments + 1] = path
end
if dry_run then arguments[#arguments + 1] = "--dry-run" end
local argv = ffi.new("const char *[?]", #arguments + 1, arguments)
ffi.C.execvp("node", ffi.cast("char **", argv))
error("cannot run the Modal Node SDK: " .. ffi.string(ffi.C.strerror(ffi.errno())), 0)
