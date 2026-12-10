local sm = require("snowmoon")
local speech = require("examples.asr.librispeech_data")
local acoustic_model = require("examples.asr.asr_model")
local checkpoint = require("examples.asr.asr_checkpoint")

local action, training_path, destination = arg[1], arg[2], arg[3]
local device = arg[5] or "cpu"
assert(action == "train" or action == "evaluate", "expected train or evaluate")
assert(training_path and destination, "expected a training feature cache and a checkpoint path")
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")
local training = speech.open(training_path, device)
local model = acoustic_model(speech.bands, speech.classes, device)
local parameters = model:parameters()
local batch_size = 8

io.stdout:setvbuf("line")
local function train(steps)
    assert(steps and steps >= 1 and steps % 1 == 0, "steps must be a positive integer")
    local optimizer = sm.optim.AdamW(parameters, { lr = 0.001 })
    local step, epoch, recent, count = 0, 0, 0, 0
    local start = os.time()
    print(("LibriSpeech CTC | %s | %d training utterances | %d steps"):format(device, training.count, steps))
    while step < steps do
        epoch = epoch + 1
        for features, targets, lengths in training.batches(batch_size, 10213 + epoch) do
            optimizer:zero_grad()
            local logits, output_lengths = model(features, lengths)
            local loss = sm.nn.ctc_loss(logits, targets, output_lengths, speech.blank)
            local value = loss:get()
            assert(value >= 0 and value < math.huge, "speech training loss became non-finite")
            loss:backward()
            optimizer:step()
            step, recent, count = step + 1, recent + value, count + 1
            if step % 50 == 0 or step == steps then
                print(("Step %d/%d | mean CTC loss %.4f | %ds elapsed")
                    :format(step, steps, recent / count, os.difftime(os.time(), start)))
                recent, count = 0, 0
            end
            if step % 128 == 0 and step < steps then
                checkpoint.save(destination, parameters)
            end
            if step == steps then break end
        end
    end
    checkpoint.save(destination, parameters)
    print("Saved speech checkpoint to " .. destination)
end

local function evaluate(path)
    local testing = speech.open(assert(path, "expected test-clean feature cache"), device)
    assert(testing.count == 2620, "expected all 2,620 official LibriSpeech test-clean utterances")
    for speaker in pairs(testing.speakers) do
        assert(not training.speakers[speaker], "LibriSpeech training and evaluation speakers overlap")
    end
    checkpoint.load(destination, parameters)
    local errors, words, utterances = 0, 0, 0
    local start = os.time()
    print("Evaluating all 2,620 LibriSpeech test-clean utterances")
    sm.no_grad(function()
        for features, _, lengths, records in testing.batches(batch_size) do
            local logits, output_lengths = model(features, lengths)
            local decoded = sm.nn.ctc_decode(logits, output_lengths, speech.blank)
            for index, record in ipairs(records) do
                local edits, count = sm.data.word_errors(record.text, speech.text(decoded[index]))
                errors, words, utterances = errors + edits, words + count, utterances + 1
            end
        end
    end)
    assert(utterances == 2620 and words > 0)
    testing.close()
    print(("LibriSpeech test-clean | WER %.2f%% (%d edits / %d reference words) | %d utterances | %ds elapsed")
        :format(100 * errors / words, errors, words, utterances, os.difftime(os.time(), start)))
end

if action == "train" then train(tonumber(arg[4] or "512")) else evaluate(arg[4]) end
training.close()
