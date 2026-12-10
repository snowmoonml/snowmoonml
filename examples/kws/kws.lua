local sm = require("snowmoon")
local speech = require("examples.kws.speech_commands")
local model = require("examples.kws.kws_model")

local root = arg[1] or "build/speech-commands/features-v1"
local steps = tonumber(arg[2] or "128")
local device = arg[3] or "cpu"
local split = arg[4] or "validation"
assert(steps and steps >= 1 and steps % 1 == 0, "steps must be a positive integer")
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")
assert(split == "validation" or split == "test", "evaluation split must be validation or test")

local class_count, batch_size = #speech.classes, 32
local train = speech.open(root, "train", device)
local evaluation = speech.open(root, split, device)
if split == "test" then assert(evaluation.count == 4890, "expected all 4,890 official test clips") end
local network = model(speech.bands, class_count, device)
local parameters = network:parameters()
local optimizer = sm.optim.AdamW(parameters, { lr = 0.001 })
local next_batch = train.sample(batch_size, 9137)
local parameter_count = 0
for _, parameter in ipairs(parameters) do parameter_count = parameter_count + parameter:numel() end

io.stdout:setvbuf("line")
print(("Speech Commands v0.02 | %s | %d parameters | %d train / %d %s clips")
    :format(device, parameter_count, train.count, evaluation.count, split))
local interval = math.max(1, math.min(100, math.ceil(steps / 4)))
local start, total_loss, batches = os.time(), 0, 0
for step = 1, steps do
    local inputs, targets = next_batch()
    optimizer:zero_grad()
    local loss = sm.nn.cross_entropy(network(inputs), targets)
    local value = loss:get()
    assert(value >= 0 and value < math.huge, "training loss became non-finite")
    loss:backward()
    optimizer:step()

    total_loss, batches = total_loss + value, batches + 1
    if step % interval == 0 or step == steps then
        print(("Step %d/%d | mean train loss %.4f | %ds elapsed")
            :format(step, steps, total_loss / batches, os.difftime(os.time(), start)))
        total_loss, batches = 0, 0
    end
end
train.close()

local correct, by_class = 0, {}
for class = 1, class_count do by_class[class] = 0 end
print(("Evaluating all %d %s clips"):format(evaluation.count, split))
sm.no_grad(function()
    for inputs, _, labels in evaluation.iterate(batch_size) do
        local logits = network(inputs):to("cpu")
        for row, label in ipairs(labels) do
            local prediction, best = 1, logits:get(row, 1)
            for class = 2, class_count do
                local score = logits:get(row, class)
                if score > best then prediction, best = class, score end
            end
            if prediction == label then
                correct = correct + 1
                by_class[label] = by_class[label] + 1
            end
        end
    end
end)
evaluation.close()
local macro = 0
for class, hits in ipairs(by_class) do
    local count = evaluation.counts[class]
    print(("%-10s %4d/%-4d %6.2f%%"):format(speech.classes[class], hits, count, 100 * hits / count))
    macro = macro + hits / count
end
print(("%s top-1 %.2f%% (%d/%d) | mean per-class %.2f%% | %ds elapsed")
    :format(split, 100 * correct / evaluation.count, correct, evaluation.count, 100 * macro / class_count,
        os.difftime(os.time(), start)))
