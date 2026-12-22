// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/DLConvertor.h>

#include <thread>

extern "C" void* dlpack_torch_producer(bool legacy) {
    const auto view = at::arange(1, 7, at::TensorOptions().dtype(at::kFloat))
                          .reshape({2, 3}).transpose(0, 1).narrow(0, 1, 2);
    if (legacy) return at::toDLPack(view);
    return at::toDLPackVersioned(view);
}

extern "C" bool dlpack_torch_consumer(void* pointer, bool legacy) {
    bool correct = false;
    // The managed tensor's deleter runs on this foreign worker thread.
    std::thread worker([&] {
        try {
            auto value = legacy ? at::fromDLPack(static_cast<DLManagedTensor*>(pointer))
                                : at::fromDLPackVersioned(static_cast<DLManagedTensorVersioned*>(pointer));
            if (value.dim() != 2 || value.size(0) != 2 || value.size(1) != 2) return;
            const auto contiguous = value.contiguous();
            const float* data = contiguous.const_data_ptr<float>();
            correct = data[0] == 2 && data[1] == 5 && data[2] == 3 && data[3] == 6;
            value.fill_(-1);
        } catch (...) {
            correct = false;
        }
    });
    worker.join();
    return correct;
}
