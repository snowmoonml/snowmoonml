-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return [=[
__device__ double negative_infinity() {
    return -__longlong_as_double(0x7ff0000000000000LL);
}

__device__ double log_add(double a, double b) {
    if (a == negative_infinity()) return b;
    if (b == negative_infinity()) return a;
    if (a < b) { double swap = a; a = b; b = swap; }
    return a + log(1.0 + exp(b - a));
}

// The band moves by at most two states per frame. Only these neighbors can
// contribute to the adjacent recurrence.
__device__ void clear_edges(double *row, ctc_index low, ctc_index high, ctc_index states) {
    if (low > 0) row[low - 1] = negative_infinity();
    if (low > 1) row[low - 2] = negative_infinity();
    if (high + 1 < states) row[high + 1] = negative_infinity();
    if (high + 2 < states) row[high + 2] = negative_infinity();
}

template<bool packed>
__device__ ctc_index row_offset(ctc_args a, const ctc_index *item, ctc_index frame) {
    return packed ? a.row_offsets[item[4] + frame] : item[3] + frame * item[1];
}

template<bool packed>
__device__ long long row_index(ctc_index state, ctc_index low) {
    return (long long)state - (packed ? (long long)low : 0);
}

template<bool packed>
__device__ void clear_row_edges(double *row, ctc_index low, ctc_index high, ctc_index states) {
    if (packed) {
        const ctc_index width = high - low + 1;
        row[-2] = row[-1] = row[width] = row[width + 1] = negative_infinity();
    } else {
        clear_edges(row, low, high, states);
    }
}

extern "C" __global__ void ctc_log_probs(ctc_args a) {
    const ctc_index stride = (ctc_index)blockDim.x * gridDim.x;
    for (ctc_index row = (ctc_index)blockDim.x * blockIdx.x + threadIdx.x; row < a.batch * a.time; row += stride) {
        const ctc_index sample = row / a.time, frame = row % a.time;
        if (frame >= a.samples[sample * 5]) continue;
        const float *input = a.logits + sample * a.batch_stride + frame * a.time_stride;
        double *output = a.probabilities + row * a.classes;
        double maximum = negative_infinity();
        bool invalid = false;
        for (ctc_index c = 0; c < a.classes; ++c) {
            double value = input[c * a.class_stride];
            invalid |= isnan(value) || value == -negative_infinity();
            maximum = fmax(maximum, value);
        }
        if (invalid || maximum == negative_infinity()) {
            atomicOr(a.status, invalid ? 1 : 2);
            for (ctc_index c = 0; c < a.classes; ++c) output[c] = negative_infinity();
            continue;
        }
        double total = 0.0;
        for (ctc_index c = 0; c < a.classes; ++c) {
            output[c] = input[c * a.class_stride] - maximum;
            total += exp(output[c]);
        }
        const double normalizer = log(total);
        for (ctc_index c = 0; c < a.classes; ++c) output[c] -= normalizer;
    }
}

template<bool packed>
__device__ double ctc_prefix(ctc_args a, ctc_index sample, const ctc_index *item,
                              const ctc_index *labels, const ctc_index *skip, const ctc_index *first,
                              const ctc_index *last, const double *log_probs) {
    const ctc_index lane = threadIdx.x, frames = item[0], states = item[1];
    double *current = a.alpha + row_offset<packed>(a, item, 0);
    for (ctc_index state = first[0] + lane; state <= last[0]; state += blockDim.x)
        current[row_index<packed>(state, first[0])] = log_probs[labels[state]];
    if (!lane) clear_row_edges<packed>(current, first[0], last[0], states);
    __syncthreads();
    for (ctc_index frame = 1; frame < frames; ++frame) {
        const double *previous = current;
        const double *emissions = log_probs + frame * a.classes;
        const ctc_index low = first[frame], high = last[frame], prior_low = packed ? first[frame - 1] : 0;
        current = a.alpha + row_offset<packed>(a, item, frame);
        for (ctc_index state = low + lane; state <= high; state += blockDim.x) {
            const long long prior = row_index<packed>(state, prior_low);
            double path = previous[prior];
            if (state) path = log_add(path, previous[prior - 1]);
            if (skip[state]) path = log_add(path, previous[prior - 2]);
            current[row_index<packed>(state, low)] = path + emissions[labels[state]];
        }
        if (!lane) clear_row_edges<packed>(current, low, high, states);
        __syncthreads();
    }
    __shared__ double likelihood;
    if (!lane) {
        const long long terminal = row_index<packed>(states - 1, first[frames - 1]);
        likelihood = states > 1 ? log_add(current[terminal], current[terminal - 1]) : current[terminal];
        if (likelihood == negative_infinity()) atomicOr(a.status, 4);
        a.losses[sample] = likelihood;
    }
    __syncthreads();
    return likelihood;
}

extern "C" __global__ void ctc_align(ctc_args a) {
    const ctc_index sample = blockIdx.x, lane = threadIdx.x;
    const ctc_index *item = a.samples + sample * 5;
    const ctc_index frames = item[0], states = item[1], base = item[2];
    if (!frames) {
        if (!lane) a.losses[sample] = 0.0;
        return;
    }
    const ctc_index *labels = a.labels + base, *skip = a.skip + base;
    const ctc_index *first = a.first + item[4], *last = a.last + item[4];
    const double *log_probs = a.probabilities + sample * a.time * a.classes;
    double *alpha = a.alpha + item[3];
    const double likelihood = ctc_prefix<false>(a, sample, item, labels, skip, first, last, log_probs);
    if (!a.derivatives || likelihood == negative_infinity()) return;

    const ctc_index *heads = a.heads + sample * a.classes, *links = a.links + base;
    double *later = a.beta + 3 * base, *earlier = later + states, *posterior = earlier + states;
    double *derivatives = a.derivatives + sample * a.time * a.classes;
    for (ctc_index state = lane; state < states; state += blockDim.x)
        later[state] = states - state <= 2 ? 0.0 : negative_infinity();
    __syncthreads();
    for (ctc_index frame = frames; frame-- > 0;) {
        const double *emissions = log_probs + frame * a.classes;
        const double *prefix = alpha + frame * states;
        const ctc_index low = first[frame], high = last[frame];
        for (ctc_index state = low + lane; state <= high; state += blockDim.x) {
            double suffix = later[state];
            posterior[state] = exp(prefix[state] + suffix - likelihood);
            later[state] = suffix + emissions[labels[state]];
        }
        if (!lane) clear_edges(later, low, high, states);
        __syncthreads();
        for (ctc_index c = lane; c < a.classes; c += blockDim.x) {
            double total = 0.0;
            for (ctc_index state = heads[c]; state <= high; state = links[state])
                if (state >= low) total += posterior[state];
            derivatives[frame * a.classes + c] = exp(emissions[c]) - total;
        }
        if (!frame) break;
        for (ctc_index state = first[frame - 1] + lane; state <= last[frame - 1]; state += blockDim.x) {
            double path = later[state];
            if (state + 1 < states) path = log_add(path, later[state + 1]);
            if (state + 2 < states && skip[state + 2]) path = log_add(path, later[state + 2]);
            earlier[state] = path;
        }
        __syncthreads();
        double *swap = later; later = earlier; earlier = swap;
    }
}

template<bool packed>
__device__ void ctc_split(ctc_args a) {
    const bool reverse = (ctc_index)blockIdx.x >= a.batch;
    const ctc_index sample = reverse ? blockIdx.x - a.batch : blockIdx.x;
    const ctc_index lane = threadIdx.x;
    const ctc_index *item = a.samples + sample * 5;
    const ctc_index frames = item[0], states = item[1], base = item[2];
    if (!frames) {
        if (!reverse && !lane) a.losses[sample] = 0.0;
        return;
    }
    const ctc_index *labels = a.labels + base, *skip = a.skip + base;
    const ctc_index *first = a.first + item[4], *last = a.last + item[4];
    const double *log_probs = a.probabilities + sample * a.time * a.classes;
    if (!reverse) {
        ctc_prefix<packed>(a, sample, item, labels, skip, first, last, log_probs);
        return;
    }

    ctc_index frame = frames - 1;
    double *later = a.beta + row_offset<packed>(a, item, frame);
    for (ctc_index state = first[frame] + lane; state <= last[frame]; state += blockDim.x)
        later[row_index<packed>(state, first[frame])] = states - state <= 2 ? 0.0 : negative_infinity();
    if (!lane) clear_row_edges<packed>(later, first[frame], last[frame], states);
    __syncthreads();
    while (frame) {
        const double *emissions = log_probs + frame * a.classes;
        const ctc_index later_low = packed ? first[frame] : 0;
        --frame;
        const ctc_index low = first[frame], high = last[frame];
        double *earlier = a.beta + row_offset<packed>(a, item, frame);
        for (ctc_index state = low + lane; state <= high; state += blockDim.x) {
            const long long next = row_index<packed>(state, later_low);
            double path = later[next] + emissions[labels[state]];
            if (state + 1 < states) path = log_add(path, later[next + 1] + emissions[labels[state + 1]]);
            if (state + 2 < states && skip[state + 2])
                path = log_add(path, later[next + 2] + emissions[labels[state + 2]]);
            earlier[row_index<packed>(state, low)] = path;
        }
        if (!lane) clear_row_edges<packed>(earlier, low, high, states);
        __syncthreads();
        later = earlier;
    }
}

// Prefix and suffix trellises are independent. Each gets its own block.
extern "C" __global__ void ctc_split_align(ctc_args a) {
    if (a.row_offsets) ctc_split<true>(a);
    else ctc_split<false>(a);
}

template<bool packed>
__device__ void ctc_posterior_rows(ctc_args a) {
    const ctc_index stride = (ctc_index)blockDim.x * gridDim.x;
    for (ctc_index i = (ctc_index)blockDim.x * blockIdx.x + threadIdx.x; i < a.batch * a.time * a.classes; i += stride) {
        const ctc_index row = i / a.classes, c = i % a.classes;
        const ctc_index sample = row / a.time, frame = row % a.time;
        const ctc_index *item = a.samples + sample * 5;
        if (frame >= item[0] || a.losses[sample] == negative_infinity()) continue;
        const ctc_index offset = row_offset<packed>(a, item, frame);
        const double *prefix = a.alpha + offset, *suffix = a.beta + offset;
        const ctc_index low = a.first[item[4] + frame], high = a.last[item[4] + frame];
        const ctc_index *links = a.links + item[2];
        const double likelihood = a.losses[sample];
        double posterior = 0.0;
        for (ctc_index state = a.heads[sample * a.classes + c]; state <= high; state = links[state]) {
            if (state < low) continue;
            const long long index = row_index<packed>(state, low);
            posterior += exp(prefix[index] + suffix[index] - likelihood);
        }
        a.derivatives[i] = exp(a.probabilities[i]) - posterior;
    }
}

extern "C" __global__ void ctc_posteriors(ctc_args a) {
    if (a.row_offsets) ctc_posterior_rows<true>(a);
    else ctc_posterior_rows<false>(a);
}

extern "C" __global__ void ctc_finish(ctc_args a) {
    if (threadIdx.x || blockIdx.x) return;
    double loss = 0.0;
    for (ctc_index sample = 0; sample < a.batch; ++sample) {
        const ctc_index states = a.samples[sample * 5 + 1];
        double divisor = (double)a.batch * (states > 1 ? (states - 1) / 2 : 1);
        loss -= a.losses[sample] * (1.0 / divisor);
    }
    a.output[0] = (float)loss;
}

extern "C" __global__ void ctc_grad(ctc_args a) {
    const ctc_index stride = (ctc_index)blockDim.x * gridDim.x;
    for (ctc_index i = (ctc_index)blockDim.x * blockIdx.x + threadIdx.x; i < a.batch * a.time * a.classes; i += stride) {
        const ctc_index row = i / a.classes, frame = row % a.time;
        const ctc_index *item = a.samples + (row / a.time) * 5;
        double divisor = (double)a.batch * (item[1] > 1 ? (item[1] - 1) / 2 : 1);
        double scale = (double)a.upstream[0] * (1.0 / divisor);
        a.output[i] = frame < item[0] ? (float)(scale * a.derivatives[i]) : 0.0f;
    }
}
]=]
