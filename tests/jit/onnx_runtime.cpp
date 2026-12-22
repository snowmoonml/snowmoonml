// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

template <typename T>
std::vector<T> read_tensor(const std::filesystem::path& path, size_t count) {
    std::ifstream file(path, std::ios::binary);
    std::vector<T> values(count);
    if (!file.read(reinterpret_cast<char*>(values.data()), count * sizeof(T)) || file.peek() != EOF) {
        throw std::runtime_error("fixture size differs from the ONNX tensor: " + path.string());
    }
    return values;
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: onnx_runtime FIXTURE_DIRECTORY MAX_ABSOLUTE_ERROR");
        const std::filesystem::path directory(argv[1]);
        const double tolerance = std::stod(argv[2]);
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "snowmoon-onnx-test");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);
        options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
        Ort::Session session(env, (directory / "model.onnx").c_str(), options);
        Ort::AllocatorWithDefaultOptions allocator;
        const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<Ort::AllocatedStringPtr> names;
        std::vector<const char*> input_names, output_names;
        std::vector<Ort::Value> inputs;
        std::vector<std::vector<float>> floats;
        std::vector<std::vector<int64_t>> integers;
        for (size_t i = 0; i < session.GetInputCount(); ++i) {
            const auto type = session.GetInputTypeInfo(i);
            const auto info = type.GetTensorTypeAndShapeInfo();
            const auto shape = info.GetShape();
            const auto path = directory / ("input" + std::to_string(i + 1) + ".bin");
            names.push_back(session.GetInputNameAllocated(i, allocator));
            input_names.push_back(names.back().get());
            switch (info.GetElementType()) {
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: {
                    floats.push_back(read_tensor<float>(path, info.GetElementCount()));
                    auto& values = floats.back();
                    inputs.push_back(Ort::Value::CreateTensor<float>(memory, values.data(), values.size(),
                                                                    shape.data(), shape.size()));
                    break;
                }
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: {
                    integers.push_back(read_tensor<int64_t>(path, info.GetElementCount()));
                    auto& values = integers.back();
                    inputs.push_back(Ort::Value::CreateTensor<int64_t>(memory, values.data(), values.size(),
                                                                      shape.data(), shape.size()));
                    break;
                }
                default: throw std::runtime_error("fixture runner accepts float32 or int64 inputs");
            }
        }
        for (size_t i = 0; i < session.GetOutputCount(); ++i) {
            names.push_back(session.GetOutputNameAllocated(i, allocator));
            output_names.push_back(names.back().get());
        }

        const auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names.data(), inputs.data(), inputs.size(),
                                         output_names.data(), output_names.size());
        for (size_t i = 0; i < outputs.size(); ++i) {
            const auto info = outputs[i].GetTensorTypeAndShapeInfo();
            if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                throw std::runtime_error("fixture runner expects FP32 outputs");
            }
            const auto path = directory / ("output" + std::to_string(i + 1) + ".bin");
            const auto expected = read_tensor<float>(path, info.GetElementCount());
            const auto* actual = outputs[i].GetTensorData<float>();
            double max_error = 0;
            for (size_t j = 0; j < expected.size(); ++j) {
                const double error = std::abs(static_cast<double>(actual[j]) - expected[j]);
                if (!std::isfinite(error)) throw std::runtime_error("nonfinite output in comparison");
                max_error = std::max(max_error, error);
            }
            std::cout << output_names[i] << " | " << expected.size() << " values | max absolute error " << max_error << '\n';
            if (max_error > tolerance) throw std::runtime_error("ONNX output exceeds the error tolerance");
        }
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}
