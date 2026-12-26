-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local speech = require("examples.kws.speech_commands")
local kws_model = require("examples.kws.kws_model")
local kws_checkpoint = require("examples.kws.kws_checkpoint")
local snapshot = require("examples.kws.logits_snapshot")
local check = require("tests.check")
local legacy = require("examples.training_checkpoint")

local source, features = os.tmpname(), os.tmpname()
os.remove(source)
os.remove(features)
assert(os.execute("mkdir -p '" .. source .. "/train' '" .. source .. "/test' '" .. features .. "'"))
local function write(path, content)
    local file = assert(io.open(path, "wb"))
    assert(file:write(content))
    assert(file:close())
end
local function save_wav(path, amplitude)
    assert(os.execute("mkdir -p '" .. path:match("^(.*)/[^/]+$") .. "'"))
    local samples = {}
    for index = 1, 16000 do samples[index] = amplitude * math.sin(index * 0.05) end
    sm.data.wav.save(path, samples, 16000, { bits = 16, overwrite = true })
end
local files, validation, testing, test_files = {}, {}, {}, {}
for class_index, class in ipairs(speech.classes) do
    if class == "_silence_" then
        save_wav(source .. "/train/_background_noise_/noise.wav", 0.1)
        save_wav(source .. "/train/_background_noise_/running_tap.wav", 0.05)
        save_wav(source .. "/test/_silence_/test.wav", 0.02)
        files[#files + 1] = "./_background_noise_/noise.wav"
        files[#files + 1] = "./_background_noise_/running_tap.wav"
        validation[#validation + 1] = "_background_noise_/running_tap.wav"
        test_files[#test_files + 1] = "./_silence_/test.wav"
    elseif class == "_unknown_" then
        save_wav(source .. "/train/_unknown_/train.wav", 0.1 + class_index * 0.01)
        save_wav(source .. "/train/_unknown_/val.wav", 0.2 + class_index * 0.01)
        save_wav(source .. "/test/_unknown_/foo_bar.wav", 0.03)
        files[#files + 1] = "./_unknown_/train.wav"
        files[#files + 1] = "./_unknown_/val.wav"
        validation[#validation + 1] = "_unknown_/val.wav"
        testing[#testing + 1] = "foo/bar"
        test_files[#test_files + 1] = "./_unknown_/foo_bar.wav"
    else
        save_wav(source .. "/train/" .. class .. "/train.wav", 0.1 + class_index * 0.01)
        save_wav(source .. "/train/" .. class .. "/val.wav", 0.2 + class_index * 0.01)
        save_wav(source .. "/test/" .. class .. "/test.wav", 0.03 + class_index * 0.005)
        files[#files + 1] = "./" .. class .. "/train.wav"
        files[#files + 1] = "./" .. class .. "/val.wav"
        validation[#validation + 1] = class .. "/val.wav"
        testing[#testing + 1] = class .. "/test.wav"
        test_files[#test_files + 1] = "./" .. class .. "/test.wav"
    end
end
table.sort(files)
table.sort(test_files)
write(source .. "/train/.files", table.concat(files, "\n") .. "\n")
write(source .. "/train/validation_list.txt", table.concat(validation, "\n") .. "\n")
write(source .. "/train/testing_list.txt", table.concat(testing, "\n") .. "\n")
write(source .. "/test/.files", table.concat(test_files, "\n") .. "\n")
local train_manifest = speech.prepare(source, features, "train")
local validation_manifest = speech.prepare(source, features, "validation")
speech.prepare(source, features, "test")

local runner = arg[-1] or "luajit"
local function run_cli(extra)
    local command = string.format("%s examples/kws/kws.lua --data '%s' --device cpu --eval-split validation %s 2>&1",
        runner, features, extra or "")
    local handle = assert(io.popen(command, "r"))
    local result = handle:read("*a")
    handle:close()
    return result
end
local function read_file(path)
    local file = assert(io.open(path, "rb"))
    local content = file:read("*a")
    file:close()
    return content
end
local function expect_ok(result, label)
    assert(result ~= "" and not result:find("traceback", 1, true), label .. " failed: " .. result)
    return result
end

local full_checkpoint, partial_checkpoint, resumed_checkpoint = os.tmpname(), os.tmpname(), os.tmpname()
local legacy_checkpoint = os.tmpname()
for _, path in ipairs({ full_checkpoint, partial_checkpoint, resumed_checkpoint, legacy_checkpoint }) do
    os.remove(path)
end
local logits_out = os.tmpname() .. ".f32"
os.remove(logits_out)
os.remove(logits_out .. ".json")
local full = expect_ok(run_cli("--steps 2 --checkpoint '" .. full_checkpoint .. "' --logits-out '"
    .. logits_out .. "'"), "KWS full run")
assert(full:find("feature " .. train_manifest.identity, 1, true), "feature identity missing from CLI output")
assert(full:find("Step 2/2", 1, true), full)
local partial = expect_ok(run_cli("--steps 1 --train-only --checkpoint '" .. partial_checkpoint .. "'"), "KWS partial run")
assert(partial:find("Step 1/1", 1, true) and not partial:find("Evaluating", 1, true), partial)
local resumed = expect_ok(run_cli("--steps 2 --resume '" .. partial_checkpoint .. "' --checkpoint '"
    .. resumed_checkpoint .. "'"), "KWS resumed run")
assert(resumed:find("Step 2/2", 1, true), resumed)
assert(read_file(full_checkpoint) == read_file(resumed_checkpoint),
    "fresh-process KWS resume diverged from uninterrupted training")
local checkpoint_prefix = read_file(full_checkpoint):sub(1, 8)
assert(checkpoint_prefix == "Snowmoon", "KWS checkpoint must use the named checkpoint format")
local metadata = require("snowmoon.core.json").decode(read_file(logits_out .. ".json"))
assert(metadata.format == 2 and metadata.split == "validation" and metadata.logits_format == "float32-le")
assert(metadata.feature_identity == validation_manifest.identity)
local metadata_network = kws_model(speech.bands, #speech.classes, "cpu")
local metadata_optimizer = sm.optim.AdamW(metadata_network:parameters(), { lr = 0.001 })
kws_checkpoint.load(full_checkpoint, metadata_network, metadata_optimizer)
assert(metadata.model_identity == kws_checkpoint.model_identity(metadata_network),
    "KWS logits metadata model identity differs from checkpoint model")
snapshot.read(logits_out, metadata)
local logits_bytes = read_file(logits_out)
write(logits_out, string.char((logits_bytes:byte(1) + 1) % 256) .. logits_bytes:sub(2))
check.fails("payload fingerprint mismatch", function() snapshot.read(logits_out, metadata) end)
write(logits_out, logits_bytes)
local changed_steps = {}
for key, value in pairs(metadata) do changed_steps[key] = value end
changed_steps.steps = 3
check.fails("steps mismatch", function() snapshot.read(logits_out, changed_steps) end)
local sidecar_path = logits_out .. ".json"
local current_sidecar = read_file(sidecar_path)
local old_sidecar = require("snowmoon.core.json").decode(current_sidecar)
old_sidecar.format, old_sidecar.logits_fingerprint = 1, nil
write(sidecar_path, require("snowmoon.core.json").encode(old_sidecar))
snapshot.read(logits_out, metadata)
write(sidecar_path, current_sidecar)
local colliding = run_cli("--steps 2 --checkpoint '" .. logits_out .. ".json' --logits-out '" .. logits_out .. "'")
assert(colliding:find("needs separate paths", 1, true), colliding)
local rehearsal = features .. "/restart-rehearsal"
local command = string.format("sh benchmarks/kws/restart.sh '%s' '%s' '%s' cpu 2 1 validation 2>&1",
    runner, features, rehearsal)
local rehearsal_process = assert(io.popen(command, "r"))
local rehearsal_log = rehearsal_process:read("*a")
rehearsal_process:close()
assert(rehearsal_log:find("PASS cpu fresh-process Speech Commands restart", 1, true), rehearsal_log)

-- Training data identity is validated on resume.
local source_other, features_other = os.tmpname(), os.tmpname()
os.remove(source_other)
os.remove(features_other)
assert(os.execute("cp -R '" .. source .. "' '" .. source_other .. "'"))
assert(os.execute("mkdir -p '" .. features_other .. "'"))
save_wav(source_other .. "/train/down/train.wav", 0.77)
speech.prepare(source_other, features_other, "train")
speech.prepare(source_other, features_other, "validation")
speech.prepare(source_other, features_other, "test")
local mismatch_command = string.format(
    "%s examples/kws/kws.lua --data '%s' --device cpu --eval-split validation --steps 2 --resume '%s' 2>&1",
    runner, features_other, partial_checkpoint)
local handle = assert(io.popen(mismatch_command, "r"))
mismatch = handle:read("*a")
handle:close()
assert(mismatch:find("training data identity mismatch", 1, true), "KWS resume accepted different feature identity: " .. mismatch)

-- Published legacy weights remain readable without optimizer state.
local trained = kws_model(speech.bands, #speech.classes, "cpu")
local trained_optimizer = sm.optim.AdamW(trained:parameters(), { lr = 0.001 })
local trained_state = kws_checkpoint.load(full_checkpoint, trained, trained_optimizer)
assert(trained_state.step == 2 and trained_state.data_identity == train_manifest.identity)
legacy.save(legacy_checkpoint, trained:parameters(), nil, 2)
local legacy_network = kws_model(speech.bands, #speech.classes, "cpu")
local legacy_steps = kws_checkpoint.load_weights(legacy_checkpoint, legacy_network)
assert(legacy_steps == 2)
for index, parameter in ipairs(trained:parameters()) do
    assert((legacy_network:parameters()[index] - parameter):abs():max():get() == 0,
        "legacy KWS weights did not restore exactly")
end
local legacy_result = expect_ok(run_cli("--steps 2 --resume '" .. legacy_checkpoint .. "'"), "legacy KWS resume")
assert(legacy_result:find("validation top-1", 1, true), legacy_result)

assert(os.execute("rm -rf '" .. source .. "' '" .. features .. "' '" .. source_other .. "' '"
    .. features_other .. "' '" .. full_checkpoint .. "' '" .. partial_checkpoint .. "' '"
    .. resumed_checkpoint .. "' '" .. legacy_checkpoint .. "' '" .. logits_out .. "' '"
    .. logits_out .. ".json'"))
print("PASS Speech Commands named checkpoint, fresh-process resume parity, data identity, and legacy weights read")
