-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local speech = require("examples.kws.speech_commands")
local model = require("examples.kws.kws_model")
local checkpoint = require("examples.kws.kws_checkpoint")
local prediction = require("examples.kws.prediction")

local usage = "Usage: snowmoon run examples/kws/predict.lua CHECKPOINT WAV [WAV ...]"
if arg[1] == "--help" or arg[1] == "-h" then
    print(usage)
    return
end
assert(#arg >= 2, usage)

local classes = #speech.classes
local network = model(speech.bands, classes, "cpu")
local step = checkpoint.load_weights(arg[1], network)
network:eval()
for i = 2, #arg do
    local samples = speech.wav_features(arg[i])
    local input = sm.tensor(samples, { 1, speech.frames, speech.bands })
    local logits = sm.no_grad(network.forward, network, input)
    local label, confidence = prediction.score(logits, 1, classes)
    print(sm.json.encode({ wav = arg[i], label = speech.classes[label], confidence = confidence,
        checkpoint_step = step }))
end
