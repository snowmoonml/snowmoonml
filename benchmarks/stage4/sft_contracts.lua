-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Stage 4 PB3 SFT contract diagnostics: chat-template validation and
-- assistant-token loss masking, packed-vs-unpacked SFT throughput and quality
-- (updates, tokens, held-out assistant loss/accuracy), plus stateful WSD
-- schedule extension/resume through the checkpoint contract.
-- Usage: luajit benchmarks/stage4/sft_contracts.lua [cpu|cuda]

local sm = require("snowmoon")
local llama = require("examples.llama.llama_model")
local fixture = require("tests.fixtures.sft_contracts")
local now = require("benchmarks.clock")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")

local function synchronize()
    if device == "cuda" then sm.cuda.synchronize() end
end

local function median(values)
    local copy = {}
    for index, value in ipairs(values) do copy[index] = value end
    table.sort(copy)
    return copy[math.floor((#copy + 1) / 2)]
end

local function tensor_list(value)
    local flat = value:to("cpu"):to_table({ flat = true })
    local result = {}
    for index = 1, #flat do result[index] = tonumber(flat[index]) end
    return result
end

local tokenizer = {}
function tokenizer:encode(text, options)
    assert(options == nil or options.add_special_tokens == false,
        "SFT fixture tokenizer only supports add_special_tokens=false")
    local ids = {}
    for index = 1, #text do
        ids[index] = assert(fixture.char_ids[text:sub(index, index)],
            "SFT fixture tokenizer is missing character: " .. text:sub(index, index))
    end
    return ids
end

local template = fixture.special_ids
local function encode_messages(messages)
    return sm.data.chat.encode(messages, {
        tokenizer = tokenizer, template = template, device = device,
        require_assistant = true,
    })
end

-- Chat formatting/masking fixture check (also verified in tests/data/chat_test.lua).
local chat_mask_error = 0
local function check_chat_fixture()
    for _, case in ipairs(fixture.cases) do
        local encoded = sm.data.chat.encode(case.messages, {
            tokenizer = tokenizer, template = template,
            require_system = case.require_system, require_assistant = case.require_assistant,
            add_generation_prompt = case.add_generation_prompt, device = device,
        })
        local rendered = sm.data.chat.render(case.messages, {
            require_system = case.require_system, require_assistant = case.require_assistant,
            add_generation_prompt = case.add_generation_prompt,
        })
        assert(rendered == case.rendered, "ChatML fixture render mismatch: " .. case.name)
        local tokens, masks, labels = tensor_list(encoded.input_ids),
            tensor_list(encoded.assistant_masks), tensor_list(encoded.labels)
        assert(#tokens == #case.tokens and #masks == #case.masks and #labels == #case.labels)
        for index = 1, #tokens do
            chat_mask_error = math.max(chat_mask_error, math.abs(tokens[index] - case.tokens[index]))
            chat_mask_error = math.max(chat_mask_error, math.abs(masks[index] - case.masks[index]))
            chat_mask_error = math.max(chat_mask_error, math.abs(labels[index] - case.labels[index]))
        end
    end
end
check_chat_fixture()
assert(chat_mask_error == 0, "chat fixture reference mismatch")

local function flat_numbers(value)
    return tensor_list(value)
end

local function pad_batch(conversations, pad_length)
    local input_ids, labels, lengths = {}, {}, {}
    local max_length = 0
    for index, encoded in ipairs(conversations) do
        input_ids[index] = encoded.input_ids
        labels[index] = encoded.labels
        local length = #flat_numbers(encoded.input_ids)
        lengths[index] = length
        if length > max_length then max_length = length end
    end
    assert(pad_length == nil or pad_length >= max_length, "pad_length is smaller than a conversation")
    local target_length = pad_length or max_length
    local ids, id_mask = sm.data.pad_sequence(input_ids, {
        padding_value = fixture.pad_id, return_mask = true, pad_to_multiple_of = nil,
    })
    local label_tensor = sm.data.pad_sequence(labels, { padding_value = fixture.ignore_index })
    -- pad_sequence pads to the longest input unless max_length is requested;
    -- append the remaining right padding when a fixed target length is needed.
    if ids:shape()[2] < target_length then
        local missing = target_length - ids:shape()[2]
        local pad_ids = sm.full({ #conversations, missing }, fixture.pad_id,
            { device = device, dtype = "int64" })
        local pad_labels = sm.full({ #conversations, missing }, fixture.ignore_index,
            { device = device, dtype = "int64" })
        local pad_mask = sm.full({ #conversations, missing }, false,
            { device = device, dtype = "bool" })
        ids = sm.concat({ ids, pad_ids }, 2)
        label_tensor = sm.concat({ label_tensor, pad_labels }, 2)
        id_mask = sm.concat({ id_mask, pad_mask }, 2)
    end
    assert(ids:shape()[1] == #conversations and ids:shape()[2] == target_length)
    local mask_values = {}
    local raw = id_mask:to("cpu"):to_table()
    for row = 1, #conversations do
        for query = 1, target_length do
            for key = 1, target_length do
                local allowed = raw[row][query] and raw[row][key]
                mask_values[#mask_values + 1] = allowed and 0 or 1
            end
        end
    end
    local attention_mask = sm.tensor(mask_values, { #conversations, target_length, target_length },
        { device = device, dtype = "float32" })
    return ids, label_tensor, attention_mask, lengths
end

local function active_target_count(labels)
    local raw = labels:to("cpu"):to_table()
    local count = 0
    for row = 1, #raw do
        for column = 2, #raw[row] do
            if tonumber(raw[row][column]) ~= fixture.ignore_index then count = count + 1 end
        end
    end
    return count
end

local function new_model()
    local config = llama.config_from_hf({
        model_type = "llama", vocab_size = fixture.vocab_size, hidden_size = 16,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 4,
        intermediate_size = 32, num_hidden_layers = 2, max_position_embeddings = 128,
        context = 128, rms_norm_eps = 1e-5, rope_theta = 10000,
        tie_word_embeddings = true, seed = 2371,
    })
    return llama.new(config, device)
end

local function loss_and_accuracy(model, ids, labels, attention_mask)
    return sm.no_grad(function()
        local logits = model(ids, { attention_mask = attention_mask })
        local batch, time, vocab = unpack(logits:shape())
        local shifted_logits = logits:slice(2, 1, time - 1):contiguous():reshape({ batch * (time - 1), vocab })
        local shifted_labels = labels:slice(2, 2, time):contiguous():reshape({ batch * (time - 1) })
        local loss = sm.nn.cross_entropy(shifted_logits, shifted_labels,
            { ignore_index = fixture.ignore_index })
        local accuracy = sm.metrics.accuracy({ ignore_index = fixture.ignore_index })
        accuracy:update(shifted_logits:detach(), shifted_labels)
        return loss:get(), accuracy:compute()
    end)
end

local train_encoded, eval_encoded = {}, {}
for _, messages in ipairs(fixture.sft_train) do train_encoded[#train_encoded + 1] = encode_messages(messages) end
for _, messages in ipairs(fixture.sft_eval) do eval_encoded[#eval_encoded + 1] = encode_messages(messages) end
local eval_ids, eval_labels, eval_mask, eval_lengths = pad_batch(eval_encoded)
assert(#eval_lengths == #fixture.sft_eval)

local function train_step(model, optimizer, ids, labels, attention_mask)
    optimizer:zero_grad()
    synchronize()
    local started = now()
    local logits = model(ids, { attention_mask = attention_mask })
    local batch, time, vocab = unpack(logits:shape())
    local shifted_logits = logits:slice(2, 1, time - 1):contiguous():reshape({ batch * (time - 1), vocab })
    local shifted_labels = labels:slice(2, 2, time):contiguous():reshape({ batch * (time - 1) })
    local loss = sm.nn.cross_entropy(shifted_logits, shifted_labels,
        { ignore_index = fixture.ignore_index })
    local value = loss:get()
    assert(value == value and value < math.huge, "SFT training loss became non-finite")
    loss:backward()
    optimizer:step()
    synchronize()
    local elapsed_ms = now() - started
    return value, elapsed_ms, batch * time, active_target_count(labels)
end

local function run_unpacked(epochs, batch_size)
    local model = new_model()
    local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.05, weight_decay = 0.01 })
    local initial_loss, initial_accuracy = loss_and_accuracy(model, eval_ids, eval_labels, eval_mask)
    local updates, rows = 0, { unpacked = 0, packed = 0 }
    local input_tokens, supervised_tokens, total_ms = 0, 0, 0
    local step_times = {}
    local padding_tokens = 0
    for epoch = 1, epochs do
        for first = 1, #train_encoded, batch_size do
            local last = math.min(#train_encoded, first + batch_size - 1)
            local batch_conversations = {}
            for index = first, last do batch_conversations[#batch_conversations + 1] = train_encoded[index] end
            local ids, labels, mask, lengths = pad_batch(batch_conversations)
            local batch_tokens = ids:shape()[1] * ids:shape()[2]
            local actual_tokens = 0
            for _, length in ipairs(lengths) do actual_tokens = actual_tokens + length end
            padding_tokens = padding_tokens + batch_tokens - actual_tokens
            local loss, elapsed_ms, processed, active = train_step(model, optimizer, ids, labels, mask)
            updates = updates + 1
            step_times[#step_times + 1] = elapsed_ms
            total_ms = total_ms + elapsed_ms
            input_tokens = input_tokens + processed
            supervised_tokens = supervised_tokens + active
            print(("STAGE4 sft_contracts_row arm=unpacked epoch=%d update=%d loss=%.9g input_tokens=%d active_targets=%d ms=%.4f")
                :format(epoch, updates, loss, processed, active, elapsed_ms))
        end
    end
    local final_loss, final_accuracy = loss_and_accuracy(model, eval_ids, eval_labels, eval_mask)
    return {
        updates = updates, epochs = epochs, batch_size = batch_size,
        initial_loss = initial_loss, initial_accuracy = initial_accuracy,
        final_loss = final_loss, final_accuracy = final_accuracy,
        input_tokens = input_tokens, supervised_tokens = supervised_tokens,
        padding_tokens = padding_tokens, seconds = total_ms / 1000,
        median_step_ms = median(step_times),
        input_tokens_per_sec = input_tokens / (total_ms / 1000),
        supervised_tokens_per_sec = supervised_tokens / (total_ms / 1000),
    }
end

local pack_length = 128
local separator = fixture.special_ids.newline
local packed_ids, pack_lengths, pack_mask, packed_documents = sm.data.pack_sequences(
    (function()
        local list = {}
        for index, encoded in ipairs(train_encoded) do list[index] = encoded.input_ids end
        return list
    end)(), {
        length = pack_length, separator = separator, padding_value = fixture.pad_id,
        return_lengths = true, return_mask = true, return_document_ids = true,
    })
local packed_labels = sm.data.pack_sequences(
    (function()
        local list = {}
        for index, encoded in ipairs(train_encoded) do list[index] = encoded.labels end
        return list
    end)(), {
        length = pack_length, separator = fixture.ignore_index,
        padding_value = fixture.ignore_index,
    })
assert(packed_ids:shape()[1] == packed_labels:shape()[1]
    and packed_ids:shape()[2] == packed_labels:shape()[2])
local packed_attention_mask = sm.data.document_mask(packed_documents)
local packed_rows = packed_ids:shape()[1]
assert(packed_documents:shape()[1] == packed_rows and packed_attention_mask:shape()[1] == packed_rows)

local function run_packed(epochs, batch_size)
    local model = new_model()
    local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.05, weight_decay = 0.01 })
    local initial_loss, initial_accuracy = loss_and_accuracy(model, eval_ids, eval_labels, eval_mask)
    local updates = 0
    local input_tokens, supervised_tokens, total_ms = 0, 0, 0
    local step_times = {}
    local padding_tokens = 0
    local row_lengths = packed_documents:to("cpu"):to_table()
    local actual_row_tokens = {}
    for row = 1, packed_rows do
        local count = 0
        for column = 1, pack_length do
            if tonumber(row_lengths[row][column]) ~= 0 then count = count + 1 end
        end
        actual_row_tokens[row] = count
    end
    for epoch = 1, epochs do
        for first = 1, packed_rows, batch_size do
            local last = math.min(packed_rows, first + batch_size - 1)
            local ids = packed_ids:slice(1, first, last):contiguous()
            local labels = packed_labels:slice(1, first, last):contiguous()
            local mask = packed_attention_mask:slice(1, first, last):contiguous()
            local batch_tokens = (last - first + 1) * pack_length
            for row = first, last do padding_tokens = padding_tokens + pack_length - actual_row_tokens[row] end
            local loss, elapsed_ms, processed, active = train_step(model, optimizer, ids, labels, mask)
            updates = updates + 1
            step_times[#step_times + 1] = elapsed_ms
            total_ms = total_ms + elapsed_ms
            input_tokens = input_tokens + processed
            supervised_tokens = supervised_tokens + active
            print(("STAGE4 sft_contracts_row arm=packed epoch=%d update=%d loss=%.9g input_tokens=%d active_targets=%d ms=%.4f")
                :format(epoch, updates, loss, processed, active, elapsed_ms))
        end
    end
    local final_loss, final_accuracy = loss_and_accuracy(model, eval_ids, eval_labels, eval_mask)
    return {
        updates = updates, epochs = epochs, batch_size = batch_size,
        initial_loss = initial_loss, initial_accuracy = initial_accuracy,
        final_loss = final_loss, final_accuracy = final_accuracy,
        input_tokens = input_tokens, supervised_tokens = supervised_tokens,
        padding_tokens = padding_tokens, seconds = total_ms / 1000,
        median_step_ms = median(step_times),
        input_tokens_per_sec = input_tokens / (total_ms / 1000),
        supervised_tokens_per_sec = supervised_tokens / (total_ms / 1000),
    }
end

local epochs = 4
local unpacked = run_unpacked(epochs, 2)
local packed = run_packed(epochs, packed_rows)
assert(unpacked.updates > packed.updates, "packed SFT must perform fewer updates per epoch")
assert(unpacked.final_loss < unpacked.initial_loss, "unpacked SFT eval loss did not decrease")
assert(packed.final_loss < packed.initial_loss, "packed SFT eval loss did not decrease")
assert(unpacked.input_tokens_per_sec > 0 and packed.input_tokens_per_sec > 0)

-- Stateful WSD schedule extension and checkpoint restore contract.
local schedule = sm.optim.schedules.warmup_stable_decay_stateful({
    initial_lr = 0.01, peak_lr = 1, min_lr = 0.1,
    warmup_steps = 1, stable_steps = 2, decay_steps = 4, decay = "linear",
})
schedule(0); schedule(1); schedule(2)
schedule:extend({ stable_steps = 4, decay_steps = 6 })
local schedule_checkpoint = os.tmpname()
os.remove(schedule_checkpoint)
sm.checkpoint.save(schedule_checkpoint, { schedule = schedule }, { overwrite = true })
local restored_schedule = sm.optim.schedules.warmup_stable_decay_stateful({
    initial_lr = 0.01, peak_lr = 1, min_lr = 0.1,
    warmup_steps = 1, stable_steps = 2, decay_steps = 4, decay = "linear",
})
sm.checkpoint.load(schedule_checkpoint, { schedule = restored_schedule })
os.remove(schedule_checkpoint)
local schedule_resume_error = 0
for step = 0, 15 do
    schedule_resume_error = math.max(schedule_resume_error,
        math.abs(schedule:value(step) - restored_schedule:value(step)))
end
schedule_resume_error = math.max(schedule_resume_error, math.abs(schedule(5) - restored_schedule(5)))
assert(schedule_resume_error <= 1e-12, "schedule extension/resume mismatch")

local tolerance = 1e-6
print(("STAGE4 sft_contracts_result passed=true device=%s epochs=%d unpacked_updates=%d packed_updates=%d unpacked_batch=%d packed_rows=%d packed_batch=%d unpacked_seconds=%.6f packed_seconds=%.6f unpacked_input_tokens_per_sec=%.6f packed_input_tokens_per_sec=%.6f unpacked_supervised_tokens_per_sec=%.6f packed_supervised_tokens_per_sec=%.6f unpacked_eval_initial_loss=%.9g unpacked_eval_final_loss=%.9g unpacked_eval_initial_accuracy=%.9g unpacked_eval_final_accuracy=%.9g packed_eval_initial_loss=%.9g packed_eval_final_loss=%.9g packed_eval_initial_accuracy=%.9g packed_eval_final_accuracy=%.9g unpacked_active_targets=%d packed_active_targets=%d unpacked_padding_tokens=%d packed_padding_tokens=%d chat_mask_error=%.9g schedule_resume_error=%.9g tolerance=%g chat_mask_passed=true unpacked_sft_passed=true packed_sft_passed=true schedule_extension_resume_passed=true update_count_effect_observed=true")
    :format(device, epochs, unpacked.updates, packed.updates, unpacked.batch_size, packed_rows,
        packed.batch_size, unpacked.seconds, packed.seconds,
        unpacked.input_tokens_per_sec, packed.input_tokens_per_sec,
        unpacked.supervised_tokens_per_sec, packed.supervised_tokens_per_sec,
        unpacked.initial_loss, unpacked.final_loss, unpacked.initial_accuracy, unpacked.final_accuracy,
        packed.initial_loss, packed.final_loss, packed.initial_accuracy, packed.final_accuracy,
        unpacked.supervised_tokens, packed.supervised_tokens,
        unpacked.padding_tokens, packed.padding_tokens, chat_mask_error, schedule_resume_error, tolerance))
