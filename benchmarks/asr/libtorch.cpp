// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#include <torch/torch.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>

namespace {

constexpr int width = 64, kernel = 25, bands = 40, classes = 29;
constexpr int parameter_count = 8;
thread_local std::string last_error;

struct Model {
    std::vector<torch::Tensor> parameters;
    torch::optim::AdamW optimizer;

    explicit Model(const float* const* values)
        : parameters(make_parameters(values)), optimizer(parameters, torch::optim::AdamWOptions(0.001)) {}

    static std::vector<torch::Tensor> make_parameters(const float* const* values) {
        const std::vector<std::vector<int64_t>> shapes = {
            {width, kernel, bands}, {width}, {width, width}, {width},
            {width, width}, {width}, {classes, width}, {classes},
        };
        std::vector<torch::Tensor> result;
        for (int i = 0; i < parameter_count; ++i) {
            result.push_back(torch::from_blob(const_cast<float*>(values[i]), shapes[i]).clone().requires_grad_(true));
        }
        return result;
    }

    torch::Tensor forward(torch::Tensor input, const torch::Tensor& lengths) const {
        const auto mask = torch::arange(input.size(1)).unsqueeze(0) >= lengths.unsqueeze(1);
        input = input.masked_fill(mask.unsqueeze(2), 0).transpose(1, 2);
        auto filters = parameters[0].transpose(1, 2);
        auto hidden = torch::conv1d(input, filters, parameters[1], {2}, {12}).transpose(1, 2).relu();
        hidden = (torch::linear(hidden, parameters[2], parameters[3]) + hidden).relu();
        hidden = (torch::linear(hidden, parameters[4], parameters[5]) + hidden).relu();
        return torch::linear(hidden, parameters[6], parameters[7]);
    }
};

}  // namespace

extern "C" {

const char* asr_reference_error() { return last_error.c_str(); }

Model* asr_reference_create(const float* const* values, const float* const* first,
                            const float* const* second, int64_t step) {
    try {
        torch::set_num_threads(1);
        auto model = std::make_unique<Model>(values);
        for (int i = 0; step > 0 && i < parameter_count; ++i) {
            const auto& parameter = model->parameters[i];
            auto state = std::make_unique<torch::optim::AdamWParamState>();
            state->step(step);
            state->exp_avg(torch::from_blob(const_cast<float*>(first[i]), parameter.sizes()).clone());
            state->exp_avg_sq(torch::from_blob(const_cast<float*>(second[i]), parameter.sizes()).clone());
            model->optimizer.state()[parameter.unsafeGetTensorImpl()] = std::move(state);
        }
        return model.release();
    } catch (const std::exception& error) {
        last_error = error.what();
        return nullptr;
    }
}

void asr_reference_destroy(Model* model) { delete model; }

static double reference_batch(Model* model, const float* features, int64_t batch, int64_t time,
                           const int64_t* lengths, const int64_t* labels, int64_t label_count,
                           const int64_t* target_lengths, float* output, size_t output_count, bool train,
                           float* logits_gradient, float* const* updated_weights, float* const* weight_gradients) {
    try {
        torch::AutoGradMode mode(train);
        if (train) model->optimizer.zero_grad();
        auto input = torch::from_blob(const_cast<float*>(features), {batch, time, bands});
        auto valid = torch::from_blob(const_cast<int64_t*>(lengths), {batch}, torch::kLong);
        auto targets = torch::from_blob(const_cast<int64_t*>(labels), {label_count}, torch::kLong);
        auto counts = torch::from_blob(const_cast<int64_t*>(target_lengths), {batch}, torch::kLong);
        auto logits = model->forward(input, valid);
        auto encoded = torch::floor_divide(valid + 1, 2);
        auto loss = torch::ctc_loss(logits.log_softmax(-1).transpose(0, 1), targets, encoded, counts,
                                    0, at::Reduction::Mean, false);
        const double value = loss.item<double>();
        TORCH_CHECK(std::isfinite(value), "non-finite reference CTC loss");
        if (train) {
            if (logits_gradient) logits.retain_grad();
            loss.backward();
            model->optimizer.step();
        }
        if (output) {
            TORCH_CHECK(static_cast<size_t>(logits.numel()) == output_count, "reference output shape mismatch");
            std::memcpy(output, logits.contiguous().data_ptr<float>(), output_count * sizeof(float));
        }
        if (logits_gradient) {
            std::memcpy(logits_gradient, logits.grad().contiguous().data_ptr<float>(), output_count * sizeof(float));
        }
        if (updated_weights) {
            for (size_t i = 0; i < model->parameters.size(); ++i) {
                const auto& parameter = model->parameters[i];
                std::memcpy(updated_weights[i], parameter.data_ptr<float>(), parameter.numel() * sizeof(float));
            }
        }
        if (weight_gradients) {
            for (size_t i = 0; i < model->parameters.size(); ++i) {
                const auto& parameter = model->parameters[i];
                std::memcpy(weight_gradients[i], parameter.grad().contiguous().data_ptr<float>(),
                            parameter.numel() * sizeof(float));
            }
        }
        return value;
    } catch (const std::exception& error) {
        last_error = error.what();
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double asr_reference_batch(Model* model, const float* features, int64_t batch, int64_t time,
                           const int64_t* lengths, const int64_t* labels, int64_t label_count,
                           const int64_t* target_lengths, float* output, size_t output_count, bool train) {
    return reference_batch(model, features, batch, time, lengths, labels, label_count, target_lengths,
                           output, output_count, train, nullptr, nullptr, nullptr);
}

double asr_reference_training_step(Model* model, const float* features, int64_t batch, int64_t time,
                                   const int64_t* lengths, const int64_t* labels, int64_t label_count,
                                   const int64_t* target_lengths, float* logits, size_t output_count,
                                   float* logits_gradient, float* const* updated_weights,
                                   float* const* weight_gradients) {
    return reference_batch(model, features, batch, time, lengths, labels, label_count, target_lengths,
                           logits, output_count, true, logits_gradient, updated_weights, weight_gradients);
}

}  // extern "C"
