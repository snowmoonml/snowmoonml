-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Usage: luajit benchmarks/stage4/pretrained_retrieval.lua [cpu|cuda] [MODEL_DIR [CHECKPOINT]]
local sm = require("snowmoon")
local gpt_neo = require("examples.tinystories.gpt_neo")
local workload = require("benchmarks.stage4.retrieval_workload")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")
local directory = arg[2] or "build/pretrained/tinystories-1m"
local model = gpt_neo.from_pretrained(directory, { device = device, context = workload.lengths[#workload.lengths] })
if arg[3] then sm.checkpoint.load_weights(arg[3], model) end
local suite = os.getenv("SNOWMOON_RETRIEVAL_SUITE") or "default"
local data = workload.prepare(sm.tokenizer.from_pretrained(directory), { suite = suite })
for _, result in ipairs(workload.evaluate(model, data, device, workload.lengths)) do
    print(("STAGE4 pretrained_retrieval device=%s suite=%s context=%d local_window=%d trials=%d correct=%d "
        .. "erased_correct=%d mean_correct_logprob_gain=%.9g loss=%.9g erased_loss=%.9g dataset_identity=%s")
        :format(device, suite, result.context, result.local_window, result.trials, result.correct,
            result.erased_correct, result.mean_correct_logprob_gain, result.loss, result.erased_loss, data.identity))
end
