-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Deterministic BERT sequence-classification training/resume CLI for a local HuggingFace-style BERT directory.
-- Usage: luajit examples/bert/train_classifier.lua --model DIR --data FILE --steps N [options]

local ffi = require("ffi")
local sm = require("snowmoon")
local bert = require("examples.bert.bert_model")
local distilbert = require("examples.bert.distilbert_model")
local files = require("snowmoon.core.checkpoint_file")
local prng = require("snowmoon.core.prng")
local uint64 = ffi.typeof("uint64_t")

local function usage()
    return table.concat({
        "Usage: luajit examples/bert/train_classifier.lua --model DIR --data FILE --steps N [options]",
        "Options:",
        "  --model DIR           local BERT sequence-classification model directory (config + Safetensors)",
        "  --data FILE           labeled TSV corpus: one 'label<TAB>text' example per line",
        "  --tokenizer-dir DIR   tokenizer directory (default: model directory)",
        "  --device cpu|cuda     device (default: cpu)",
        "  --precision MODE      float32|float64 training precision (default: model dtype)",
        "  --context N           training context length (default: model context)",
        "  --batch-size N        examples per batch (default: 1)",
        "  --steps N             total optimizer updates (default: 4)",
        "  --lr F                AdamW learning rate (default: 0.001)",
        "  --seed N              deterministic data-order seed (default: 1)",
        "  --checkpoint PATH     save model+optimizer+step state after training",
        "  --resume PATH         resume model+optimizer+step state from checkpoint",
        "  --output DIR          save trained HuggingFace BERT classifier files to DIR",
        "  --overwrite           replace checkpoint/output files created by this run",
        "  --help                show this help",
    }, "\n")
end

local function integer(value, label, minimum)
    assert(type(value) == "number" and value >= minimum and value < 2^53 and value % 1 == 0,
        label .. " must be an exact integer >= " .. minimum)
    return value
end

local function positive_number(value, label)
    assert(type(value) == "number" and value == value and value > 0 and value < math.huge,
        label .. " must be positive and finite")
    return value
end

local function parse_args(argv)
    local options = { device = "cpu", batch_size = 1, steps = 4, lr = 0.001, seed = 1 }
    local index = 1
    while index <= #argv do
        local key = argv[index]
        if key == "--help" then
            options.help = true
            index = index + 1
        elseif key == "--overwrite" then
            options.overwrite = true
            index = index + 1
        elseif key == "--model" or key == "--data" or key == "--tokenizer-dir" or key == "--device"
            or key == "--precision" or key == "--context" or key == "--batch-size" or key == "--steps" or key == "--lr"
            or key == "--seed" or key == "--checkpoint" or key == "--resume" or key == "--output" then
            local value = argv[index + 1]
            assert(value ~= nil, "missing value for " .. key)
            if key == "--model" then options.model = value
            elseif key == "--data" then options.data = value
            elseif key == "--tokenizer-dir" then options.tokenizer_dir = value
            elseif key == "--device" then options.device = value
            elseif key == "--precision" then options.precision = value
            elseif key == "--context" then options.context = tonumber(value)
            elseif key == "--batch-size" then options.batch_size = tonumber(value)
            elseif key == "--steps" then options.steps = tonumber(value)
            elseif key == "--lr" then options.lr = tonumber(value)
            elseif key == "--seed" then options.seed = tonumber(value)
            elseif key == "--checkpoint" then options.checkpoint = value
            elseif key == "--resume" then options.resume = value
            elseif key == "--output" then options.output = value
            end
            index = index + 2
        else
            error("unknown option: " .. tostring(key), 0)
        end
    end
    return options
end

local function read_file(path, label)
    local file = assert(io.open(path, "rb"), "cannot read " .. label .. ": " .. path)
    local content = file:read("*a")
    file:close()
    return content
end

local function record(initial, validate)
    local current = initial
    return {
        state_dict = function() return current end,
        prepare_load_state_dict = function(_, saved)
            assert(type(saved) == "table" and not getmetatable(saved),
                "invalid BERT classifier training checkpoint state")
            validate(saved)
            return function() current = saved end
        end,
        get = function() return current end,
    }
end

-- Deterministic 31-bit LCG with exact uint64 arithmetic. Sampler version 2
-- replaces the earlier imprecise Lua-number window order.
local function next_random(state)
    return tonumber((uint64(state) * 1103515245ULL + 12345ULL) % 2147483648ULL)
end

local function new_hash()
    local a, b, length = 0, 0, 0
    local hash = {}
    function hash.feed(text)
        text = tostring(text)
        length = length + #text
        for index = 1, #text do
            local byte = text:byte(index)
            a = (a * 257 + byte) % 2147483647
            b = (b * 65599 + byte) % 2147483629
        end
    end
    function hash.field(value)
        local text = tostring(value)
        hash.feed(#text .. ":" .. text .. ";")
    end
    function hash.finish()
        return ("%d-%d-%d"):format(length, a, b)
    end
    return hash
end

local function feed_value(hash, value, depth)
    assert(depth <= 29, "BERT classifier identity value is nested too deeply")
    local kind = type(value)
    if kind == "string" then
        hash.feed("s")
        hash.field(value)
    elseif kind == "number" then
        assert(value == value and math.abs(value) < math.huge, "BERT classifier identity value is non-finite")
        hash.feed("n")
        hash.field(string.format("%.17g", value))
    elseif kind == "boolean" then
        hash.feed(value and "t" or "f")
    elseif kind == "table" then
        hash.feed("t")
        local keys = {}
        for key in pairs(value) do
            assert(type(key) == "string" or type(key) == "number", "BERT classifier identity table key must be scalar")
            keys[#keys + 1] = key
        end
        table.sort(keys, function(left, right)
            local lt, rt = type(left), type(right)
            if lt ~= rt then return lt < rt end
            if lt == "number" then return left < right end
            return left < right
        end)
        hash.field(#keys)
        for _, key in ipairs(keys) do
            feed_value(hash, key, depth + 1)
            feed_value(hash, value[key], depth + 1)
        end
        hash.feed("}")
    else
        error("BERT classifier identity value has unsupported type: " .. kind)
    end
end

local function load_examples(text, tokenizer, context)
    local samples = {}
    local position = 1
    while position <= #text do
        local newline = text:find("\n", position, true)
        local line = newline and text:sub(position, newline - 1) or text:sub(position)
        if line:sub(-1) == "\r" then line = line:sub(1, -2) end
        if line ~= "" then
            local label_text, example_text = line:match("^(%d+)\t(.+)$")
            assert(label_text ~= nil and example_text ~= nil and example_text ~= "",
                "classifier data line must be 'label<TAB>text'")
            local label = tonumber(label_text)
            assert(label == label and label >= 0 and label < 2^53 and label % 1 == 0,
                "classifier label must be a non-negative exact integer")
            local tokens = tokenizer:encode(example_text)
            assert(#tokens >= 1, "classifier example encoded to no tokens")
            if #tokens > context then
                local truncated = {}
                for index = 1, context do truncated[index] = tokens[index] end
                tokens = truncated
            end
            samples[#samples + 1] = { label = label, tokens = tokens }
        end
        if newline == nil then break end
        position = newline + 1
    end
    assert(#samples >= 1, "classifier data must contain at least one example")
    return samples
end

local function batch_at(samples, context, batch_size, seed, step, device, num_labels)
    local state = tonumber((uint64(seed % 2147483648) * 48271ULL
        + uint64(step % 2147483648) * 69621ULL + 17ULL) % 2147483648ULL)
    if state == 0 then state = 1 end
    local function next_value()
        state = tonumber((uint64(state) * 1103515245ULL + 12345ULL) % 2147483648ULL)
        return state
    end
    local ids, masks, labels = {}, {}, {}
    for row = 1, batch_size do
        local sample = samples[1 + (next_value() % #samples)]
        assert(sample.label < num_labels, "classifier label is outside the model num_labels range")
        -- Cross-entropy classes are one-based; training data preserves the
        -- zero-based HuggingFace label convention.
        labels[row] = sample.label + 1
        for position = 1, context do
            local token = sample.tokens[position]
            if token ~= nil then
                ids[#ids + 1] = token
                masks[#masks + 1] = 0
            else
                ids[#ids + 1] = 0
                masks[#masks + 1] = 1
            end
        end
    end
    return sm.indices(ids, { batch_size, context }, { device = device, dtype = "int64" }),
        sm.tensor(masks, { batch_size, context }, { device = device, dtype = "float32" }),
        sm.indices(labels, { batch_size }, { device = device, dtype = "int64" })
end

local function run(options)
    assert(type(options.model) == "string" and options.model ~= "", "train requires --model DIR")
    assert(type(options.data) == "string" and options.data ~= "", "train requires --data FILE")
    assert(options.device == "cpu" or options.device == "cuda", "--device must be cpu or cuda")
    integer(options.batch_size, "--batch-size", 1)
    integer(options.steps, "--steps", 0)
    integer(options.seed, "--seed", 0)
    positive_number(options.lr, "--lr")
    if options.context ~= nil then integer(options.context, "--context", 1) end
    if options.checkpoint ~= nil then
        assert(type(options.checkpoint) == "string" and options.checkpoint ~= "", "--checkpoint must be a path")
    end
    if options.resume ~= nil then
        assert(type(options.resume) == "string" and options.resume ~= "", "--resume must be a path")
        assert(files.exists(options.resume), "resume checkpoint does not exist: " .. options.resume)
    end
    if options.output ~= nil then
        assert(type(options.output) == "string" and options.output ~= "", "--output must be a directory")
    end
    local tokenizer = sm.tokenizer.from_pretrained(options.tokenizer_dir or options.model)
    if options.precision ~= nil then
        assert(options.precision == "float32" or options.precision == "float64",
            "--precision must be float32 or float64")
    end
    local raw_config = sm.json.decode(read_file(options.model .. "/config.json", "model config"))
    local model_type = raw_config.model_type
    local family, label
    if model_type == "distilbert" then
        family, label = distilbert, "DistilBERT"
    elseif model_type == "bert" then
        family, label = bert, "BERT"
    else
        error("unsupported classifier model_type: " .. tostring(model_type), 0)
    end
    local load_options = { device = options.device }
    if options.precision ~= nil then load_options.dtype = options.precision end
    if options.context ~= nil then load_options.context = options.context end
    load_options.sequence_classification = true
    local model = family.from_pretrained(options.model, load_options)
    local config = model.config
    local precision = config.dtype or "float32"
    assert(precision == "float32" or precision == "float64",
        label .. " classifier training requires float32 or float64 precision; pass --precision float32 or --precision float64")
    assert(config.num_labels ~= nil and config.num_labels >= 1,
        label .. " classifier training requires a model with num_labels")
    assert(config.pad_token_id == 0,
        label .. " classifier training requires pad_token_id = 0 for padded batches")
    local context = config.context
    local text = read_file(options.data, "training data")
    local samples = load_examples(text, tokenizer, context)
    for _, sample in ipairs(samples) do
        assert(sample.label < config.num_labels,
            "classifier label is outside the model num_labels range")
        for _, token in ipairs(sample.tokens) do
            assert(type(token) == "number" and token >= 1 and token <= config.vocab_size,
                "training token ID is outside the model vocabulary")
        end
    end
    local model_hash = new_hash()
    model_hash.field(label .. "-classifier-model-v1")
    feed_value(model_hash, config, 0)
    local model_identity = model_hash.finish()
    local tokenizer_hash = new_hash()
    tokenizer_hash.field(label .. "-classifier-tokenizer-v1")
    feed_value(tokenizer_hash, tokenizer:state_dict(), 0)
    local tokenizer_identity = tokenizer_hash.finish()
    local data_hash = new_hash()
    data_hash.field(label .. "-classifier-data-v1")
    data_hash.field(#text)
    data_hash.feed(text)
    data_hash.field(#samples)
    for _, sample in ipairs(samples) do
        data_hash.field(sample.label)
        data_hash.field(#sample.tokens)
        for _, token in ipairs(sample.tokens) do data_hash.field(token) end
    end
    local data_identity = data_hash.finish()
    local parameters = model:parameters()
    local optimizer = sm.optim.AdamW(parameters, { lr = options.lr })
    local training = record({
        step = 0, lr = options.lr, seed = options.seed, batch_size = options.batch_size,
        context = context, data_examples = #samples, sampler_version = 2,
        precision = precision, num_labels = config.num_labels,
        model_identity = model_identity, tokenizer_identity = tokenizer_identity,
        data_identity = data_identity,
    }, function(saved)
        assert(type(saved.step) == "number" and saved.step >= 0 and saved.step <= options.steps
            and saved.step % 1 == 0, "invalid checkpoint training step")
        assert(saved.lr == options.lr and saved.seed == options.seed
            and saved.batch_size == options.batch_size and saved.context == context,
            "checkpoint training settings do not match current options")
        assert(saved.sampler_version == 2,
            "unsupported " .. label .. " classifier training checkpoint sampler version; restart from a version 2 checkpoint")
        assert(saved.model_identity == model_identity, "checkpoint model identity mismatch")
        assert(saved.tokenizer_identity == tokenizer_identity, "checkpoint tokenizer identity mismatch")
        assert(saved.precision == precision, "checkpoint training precision mismatch")
        assert(saved.data_identity == data_identity, "checkpoint training data identity mismatch")
        assert(saved.data_examples == #samples, "checkpoint training data example count mismatch")
        assert(saved.num_labels == config.num_labels, "checkpoint training num_labels mismatch")
    end)
    local components = { model = model, optimizer = optimizer, training = training }
    for name, module in model:named_modules() do
        if prng.is_generator(module.generator) and module.probability > 0 then
            components["rng." .. name] = module.generator
        end
    end
    if options.resume ~= nil then
        sm.checkpoint.load(options.resume, components)
    end
    local step = training.get().step
    local final_loss
    while step < options.steps do
        step = step + 1
        optimizer:zero_grad()
        local inputs, mask, labels = batch_at(samples, context, options.batch_size,
            options.seed, step, options.device, config.num_labels)
        local logits = model(inputs, { attention_mask = mask })
        local loss = sm.nn.cross_entropy(logits, labels)
        final_loss = loss:get()
        assert(final_loss == final_loss and final_loss >= 0 and final_loss < math.huge,
            "training produced a non-finite loss")
        loss:backward()
        optimizer:step()
        training.get().step = step
        training.get().last_loss = final_loss
    end
    if final_loss == nil then final_loss = training.get().last_loss end
    if options.checkpoint ~= nil then
        sm.checkpoint.save(options.checkpoint, components, { overwrite = options.overwrite == true })
    end
    if options.output ~= nil then
        family.save_pretrained(model, options.output, { overwrite = options.overwrite == true })
    end
    print(("step=%d loss=%.8f"):format(step, final_loss or 0))
end

if arg ~= nil and arg[0] ~= nil and tostring(arg[0]):find("train_classifier.lua", 1, true) ~= nil then
    local ok, options = pcall(parse_args, arg)
    if not ok then
        io.stderr:write(tostring(options) .. "\n")
        os.exit(1)
    end
    if options.help then
        print(usage())
    else
        local success, problem = pcall(run, options)
        if not success then
            io.stderr:write(tostring(problem) .. "\n")
            os.exit(1)
        end
    end
end

return { run = run, parse_args = parse_args, _next_random = next_random, load_examples = load_examples }
