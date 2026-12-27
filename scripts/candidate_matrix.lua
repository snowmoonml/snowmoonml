-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Usage: luajit scripts/candidate_matrix.lua CANDIDATE_DIR [QUALIFICATION_LOG_DIR ...]
local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")
local inputs = require("benchmarks.stage4.tinystories_inputs")
local validate_pretrained_cache = require("benchmarks.stage4.pretrained_cache_contract")
local stage4 = require("benchmarks.stage4.regression_checks")
local context_parallel = require("benchmarks.stage4.context_parallel_results")
local gpt2_replay = require("benchmarks.stage4.gpt2_replay_contract")
local package_evidence = require("scripts.package_evidence")
assert(#arg >= 1, "expected a candidate directory followed by any qualification log directories")

local profiles = {
    ["macos-arm64"] = { host = "Darwin/arm64", release_device = "cpu", pretrained = true,
        gates = { "test-ml", "test-rock", "test-cuda-bundle", "docs", "test-release", "fuzz" } },
    ["linux-x86_64"] = { host = "Linux/x86_64", release_device = "cpu",
        gates = { "test-ml", "test-rock", "test-cuda-bundle", "test-release", "fuzz" } },
    ["cuda-t4"] = { host = "Linux/x86_64", devices = 1, release_device = "cuda",
        gates = { "gpu-identity", "test-cuda", "test-cuda-compile", "test-rock", "test-release" } },
    ["cuda-bf16"] = { host = "Linux/x86_64", devices = 1, release_device = "cuda", pretrained = true,
        gates = { "gpu-identity", "test-cuda", "test-cuda-compile", "cuda-bf16", "test-rock", "test-release" } },
    ["nccl-2"] = { host = "Linux/x86_64", devices = 2,
        gates = { "gpu-identity", "test-cuda-context-parallel", "test-cuda-topology", "context-parallel-sweep" } },
}
local pretrained_workloads = { "pretrained", "pretrained_finetune", "pretrained_long" }
for _, profile in pairs(profiles) do
    local gates = profile.gates
    if profile.release_device then gates[#gates + 1] = "release-corpus" end
    if profile.pretrained then
        gates[#gates + 1] = "pretrained-inputs"
        for _, workload in ipairs(pretrained_workloads) do
            gates[#gates + 1] = workload
            gates[#gates + 1] = workload .. "-contract"
        end
        gates[#gates + 1] = "pretrained-cache"
        gates[#gates + 1] = "pretrained-cache-contract"
    elseif profile.release_device then
        gates[#gates + 1] = "release-tokenizer"
    end
end

local function quote(value)
    return "'" .. value:gsub("'", "'\\''") .. "'"
end

local function regular(directory, relative)
    assert(not relative:find("[%z\1-\31\127\\]") and not relative:match("^/")
        and not relative:match("/$") and not relative:find("//", 1, true) and relative ~= "",
        "invalid evidence path: " .. relative)
    for name in relative:gmatch("[^/]+") do
        assert(name ~= "." and name ~= "..", "invalid evidence path: " .. relative)
    end
    local path = directory .. "/" .. relative
    assert(files.absolute(path) == path and os.execute("test -f " .. quote(path)) == 0,
        "expected a regular file within its artifact directory: " .. path)
    return path
end

local function read(path)
    return files.with_file(path, "rb", function(file) return assert(file:read("*a")) end)
end

local function read_command(command)
    return files.with_open_file(assert(io.popen(command, "r")), function(file) return assert(file:read("*a")) end)
end

local function is_digest(value)
    return type(value) == "string" and #value == 64 and value:match("^[0-9a-f]+$") ~= nil
end

local checksum = os.execute("command -v sha256sum >/dev/null 2>&1") == 0 and "sha256sum" or "shasum -a 256"
local function digest(path)
    local output = read_command(checksum .. " < " .. quote(path))
    local value = output:match("^([0-9a-f]+) [ *]%-\n$")
    assert(is_digest(value), "could not read SHA-256 for " .. path)
    return value
end

local function checked_evidence(directory)
    local checked, digests = {}, {}
    for line in io.lines(regular(directory, "SHA256SUMS")) do
        local expected, relative = line:match("^([0-9a-f]+) [ *]%./(.+)$")
        assert(is_digest(expected) and not checked[relative], "invalid or repeated evidence checksum record")
        local path = regular(directory, relative)
        assert(digest(path) == expected, "evidence checksum mismatch: " .. path)
        checked[relative], digests[relative] = path, expected
    end
    return checked, digests
end

local function read_metadata(path)
    local metadata = {}
    for line in io.lines(path) do
        local name, value = line:match("^([%w_]+)\t([^\t\r\n]+)$")
        assert(name and not metadata[name], "invalid or repeated candidate metadata: " .. line)
        metadata[name] = value
    end
    return metadata
end

local function read_gates(path, checked)
    local gates = {}
    files.with_file(path, "rb", function(file)
        assert(file:read("*l") == "gate\tstatus\tlog", "invalid evidence gate header")
        for line in file:lines() do
            local gate, status, log = line:match("^([%w_-]+)\t([a-z]+)\t([^\t\r\n]+)$")
            assert(gate and not gates[gate], "invalid or repeated evidence gate: " .. line)
            if status == "pass" then
                assert(log == gate .. ".log" and checked[log], "expected a checksummed passing gate log: " .. gate)
            else
                assert(status == "skip" and log == "-", "invalid or failed evidence gate: " .. gate)
            end
            gates[gate] = status
        end
    end)
    return gates
end

local function pci_bus_id(value)
    assert(type(value) == "string", "missing GPU PCI bus identifier")
    local domain, bus, device, fn = value:lower():match("^(%x+):(%x%x):(%x%x)%.([0-7])$")
    assert(domain and (#domain == 4 or #domain == 8), "invalid GPU PCI bus identifier")
    return ("%08x:%s:%s.%s"):format(tonumber(domain, 16), bus, device, fn)
end

local function read_devices(profile, path, count)
    local devices, seen = {}, {}
    for line in io.lines(path) do
        local row = json.decode(line)
        assert(type(row) == "table" and type(row.gpu) == "string" and row.gpu:match("%S")
            and type(row.capability) == "string", "invalid GPU identity")
        for _, key in ipairs({ "driver_release", "driver_api", "runtime", "nvrtc" }) do
            local version = row[key]
            assert(type(version) == "string" and (version:match("^%d+%.%d+$") or version:match("^%d+%.%d+%.%d+$")),
                "invalid GPU field: " .. key)
        end
        local identifier = pci_bus_id(row.pci_bus_id)
        assert(not seen[identifier], "GPU identity repeats a physical PCI device")
        seen[identifier] = true
        local major, minor = row.capability:match("^(%d+)%.(%d+)$")
        major, minor = tonumber(major), tonumber(minor)
        assert(major and (major >= 8 or (major == 7 and minor >= 5)), "unsupported GPU capability")
        local name = row.gpu:lower()
        if profile == "cuda-t4" then
            assert(major == 7 and minor == 5 and name:match("%f[%w]t4%f[%W]"),
                "cuda-t4 requires an NVIDIA T4 at capability 7.5")
        elseif profile == "cuda-bf16" then
            assert(major >= 8 and (name:match("%f[%w]l4%f[%W]") or name:match("%f[%w]a10g?%f[%W]")),
                "cuda-bf16 requires an NVIDIA A10, A10G, or L4")
        end
        devices[#devices + 1] = row
    end
    assert(#devices == count, "unexpected GPU identity count for " .. profile)
    return devices
end

local function check_context_parallel_sweep(checked)
    local rank_log = assert(checked["context-parallel/ranks.log"], "missing checksummed context parallel rank log")
    local report = assert(checked["context-parallel/report.jsonl"], "missing checksummed context parallel report")
    context_parallel.verify_qualification(rank_log, report, checked)
end

local function archive_entry(archive, entry)
    local contents = read_command("tar -xOzf " .. quote(archive) .. " " .. quote(entry))
    assert(contents ~= "", "missing archived entry: " .. entry)
    return contents
end

local function check_release_inputs(rules, digests, engine_archive)
    local corpus = archive_entry(engine_archive, "examples/tiny_gpt/shakespeare.sha256"):match("^([0-9a-f]+)\n$")
    assert(is_digest(corpus) and digests["inputs/corpus.txt"] == corpus,
        "release corpus differs from the candidate pin")
    local fixture = json.decode(archive_entry(engine_archive, "benchmarks/stage4/tinystories_reference.json"))
    local function matching_input(name)
        local expected = fixture.files_sha256[name]
        assert(is_digest(expected) and digests["inputs/tinystories/" .. name] == expected,
            "TinyStories input differs from the candidate pin: " .. name)
    end
    for _, name in ipairs(inputs.tokenizer) do matching_input(name) end
    if rules.pretrained then
        for _, name in ipairs(inputs.model) do matching_input(name) end
    end
    return fixture
end

local function check_pretrained(rules, checked, engine_archive, fixture)
    for _, workload in ipairs(pretrained_workloads) do
        local reference = fixture
        if workload ~= "pretrained" then
            reference = json.decode(archive_entry(engine_archive, "benchmarks/stage4/" .. stage4.fixture_filename(workload)))
            assert(reference.model == fixture.model and reference.revision == fixture.revision,
                "archived TinyStories fixtures disagree on model or revision: " .. workload)
        end
        stage4.validate_pretrained(checked[workload .. ".log"], workload, rules.release_device, reference)
    end
    validate_pretrained_cache(checked["pretrained-cache.log"], rules.release_device, fixture)
end

local function check_gpt2_replay(device, checked, digests, engine_archive)
    local marker = "PASS " .. device .. " GPT-2 corpus restart at update 3 with identical checkpoint and model export"
    assert(read(checked["test-release.log"]):find("\n" .. marker .. "\n", 1, true),
        "missing installed GPT-2 restart result for " .. device)
    local prefix = "checkpoint-replay/gpt2/"
    local function equal(left, right)
        local first = digests[prefix .. left]
        assert(first and first == digests[prefix .. right], "missing or changed GPT-2 replay artifact: " .. right)
    end
    equal("full.updates", "replayed.updates")
    equal("full.chk", "resumed.chk")
    equal("full/config.json", "resumed/config.json")
    equal("full/model.safetensors", "resumed/model.safetensors")
    local tokenizer = assert(checked["inputs/tinystories/vocab.json"]):match("^(.*)/vocab%.json$")
    inputs.assert_unshadowed(tokenizer)
    local recipe = json.decode(archive_entry(engine_archive, "benchmarks/stage4/gpt2_resume_fixture.json"))
    gpt2_replay.validate(function(name)
        return assert(checked[prefix .. name], "missing checksummed GPT-2 replay artifact: " .. name)
    end, checked["inputs/corpus.txt"], tokenizer, recipe)
end

local candidate = files.absolute(arg[1])
local manifest_path = regular(candidate, "candidate.json")
local manifest_text = read(manifest_path)
local manifest = json.decode(manifest_text)
assert(type(manifest) == "table" and manifest.format == 1, "unsupported candidate manifest format")
local digest_value = digest(manifest_path)
local revisions, archives = {}, {}
for _, name in ipairs({ "engine", "docs" }) do
    local record, archive = manifest[name], name .. ".tar.gz"
    assert(type(record) == "table" and record.archive == archive and is_digest(record.sha256)
        and type(record.dirty) == "boolean" and type(record.revision) == "string"
        and (#record.revision == 40 or #record.revision == 64) and record.revision:match("^[0-9a-f]+$"),
        "invalid candidate archive record: " .. name)
    archives[name] = regular(candidate, archive)
    assert(digest(archives[name]) == record.sha256, "candidate archive checksum mismatch: " .. archive)
    revisions[name] = record.revision .. (record.dirty and "-dirty" or "")
end
local luajit_revision = read_command("tar -xOzf " .. quote(archives.engine)
    .. " third-party/luajit.commit"):match("^([0-9a-f]+)\n$")
assert(luajit_revision and #luajit_revision == 40, "invalid candidate LuaJIT pin")

local summary = { format = 1, candidate_manifest_sha256 = digest_value, luajit_revision = luajit_revision,
    complete = false, profiles = {} }
local pending = 0
local package_source
for name, rules in pairs(profiles) do
    summary.profiles[name] = { status = "pending", host = rules.host, required_gates = rules.gates }
    pending = pending + 1
end
for index = 2, #arg do
    local directory = files.absolute(arg[index])
    local checked, digests = checked_evidence(directory)
    assert(checked["candidate.tsv"] and checked["source-candidate.json"] and checked["gates.tsv"],
        "qualification evidence is missing checksummed metadata: " .. directory)
    local metadata = read_metadata(checked["candidate.tsv"])
    assert(read(checked["source-candidate.json"]) == manifest_text and metadata.candidate_manifest_sha256 == digest_value
        and metadata.engine_revision == revisions.engine and metadata.docs_revision == revisions.docs,
        "qualification evidence belongs to a different candidate: " .. directory)
    assert(metadata.luajit_revision == luajit_revision, "qualification evidence uses a different LuaJIT pin")
    local name = metadata.qualification_profile
    local rules = assert(profiles[name], "missing or unrecognized qualification profile in " .. directory)
    local status_path = assert(checked["qualification-status.tsv"], "missing qualification completion record")
    local status = read_metadata(status_path)
    assert(status.profile == name and status.exit_status == "0",
        "qualification did not finish successfully: " .. name)
    local row = summary.profiles[name]
    assert(row.status == "pending", "duplicate qualification profile: " .. name)
    assert(metadata.host == rules.host, "host does not match qualification profile: " .. name)
    local gates = read_gates(checked["gates.tsv"], checked)
    for _, gate in ipairs(rules.gates) do
        local observed = gate
        if gate == "release-tokenizer" and gates["pretrained-inputs"] == "pass" then observed = "pretrained-inputs" end
        assert(gates[observed] == "pass", "missing required passing gate for " .. name .. ": " .. gate)
        assert(files.with_file(checked[observed .. ".log"], "rb", function(log) return log:read(1) end),
            "empty required passing gate log for " .. name .. ": " .. gate)
    end
    if rules.devices then row.devices = read_devices(name, checked["gpu-identity.log"], rules.devices) end
    if name == "nccl-2" then check_context_parallel_sweep(checked) end
    if rules.release_device then
        package_source = package_source or package_evidence.read_source(archives.engine)
        row.package = package_evidence.verify(package_source, checked, digests, {
            host = rules.host, engine = revisions.engine, docs = revisions.docs, luajit = luajit_revision,
        })
        local fixture = check_release_inputs(rules, digests, archives.engine)
        check_gpt2_replay(rules.release_device, checked, digests, archives.engine)
        if rules.pretrained then check_pretrained(rules, checked, archives.engine, fixture) end
    end
    row.status, row.evidence = "pass", directory
    pending = pending - 1
end
summary.complete = pending == 0
print(json.encode(summary, { indent = 2 }))
