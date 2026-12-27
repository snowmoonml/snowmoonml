// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/DLConvertor.h>
#include <torch/version.h>

#include <atomic>
#include <memory>
#include <thread>
#include <vector>

namespace {
std::atomic<int> producer_releases{0};

at::Tensor consume(void* pointer, bool legacy) {
    return legacy ? at::fromDLPack(static_cast<DLManagedTensor*>(pointer))
                  : at::fromDLPackVersioned(static_cast<DLManagedTensorVersioned*>(pointer));
}
}  // namespace

extern "C" const char* dlpack_torch_version() { return TORCH_VERSION; }
extern "C" int dlpack_torch_producer_releases() { return producer_releases.load(); }

extern "C" void* dlpack_torch_producer(bool legacy) {
    const auto data = std::shared_ptr<float[]>(new float[6]{1, 2, 3, 4, 5, 6});
    const auto view = at::from_blob(data.get(), {2, 3}, [data](void*) { ++producer_releases; },
                          at::TensorOptions().dtype(at::kFloat)).transpose(0, 1).narrow(0, 1, 2);
    if (legacy) return at::toDLPack(view);
    return at::toDLPackVersioned(view);
}

extern "C" bool dlpack_torch_consumer(void* pointer, bool legacy) {
    bool correct = false;
    // The managed tensor's deleter runs on this foreign worker thread.
    std::thread worker([&] {
        try {
            auto value = consume(pointer, legacy);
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

extern "C" void* dlpack_torch_child(void* pointer, bool legacy, bool contiguous) {
    try {
        const auto parent = consume(pointer, legacy);
        if (parent.scalar_type() != at::kDouble || parent.sizes() != at::IntArrayRef({2, 2})
            || parent.stride(0) != (contiguous ? 2 : 1) || parent.stride(1) != (contiguous ? 1 : 3)) {
            return nullptr;
        }
        return new at::Tensor(parent.select(0, 1));
    } catch (...) {
        return nullptr;
    }
}

extern "C" bool dlpack_torch_child_check(void* child, double first, double second, bool write) {
    try {
        auto& tensor = *static_cast<at::Tensor*>(child);
        if (tensor[0].item<double>() != first || tensor[1].item<double>() != second) return false;
        if (write) tensor[1].fill_(-7);
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" void dlpack_torch_child_release(void* child) {
    delete static_cast<at::Tensor*>(child);
}

extern "C" void dlpack_torch_release_copies(void** children, int count) {
    constexpr int workers = 4;
    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (int worker = 0; worker < workers; ++worker) {
        threads.emplace_back([=] {
            for (int index = count - 1 - worker; index >= 0; index -= workers) {
                dlpack_torch_child_release(children[index]);
            }
        });
    }
    for (auto& thread : threads) thread.join();
}
