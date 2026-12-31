-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return [==[extern "C" __global__ void sm_scatter_kernel(const __grid_constant__ sm_axis_index args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    SM_GRID_LOOP(item, args.count) {
        sm_index to;
        if (!indexed_offset(args, shape, item, to)) continue;
        if (args.written) {
            const unsigned int bit = 1u << (to % 32);
            if (atomicOr(args.written + to / 32, bit) & bit) {
                atomicOr((unsigned int *)args.status, 2u);
                continue;
            }
        }
        const sm_index from = position(item, shape, shape + 3 * args.rank, args.rank);
        copy_element_bits(args.output, to, args.values, from, args.value_bytes);
    }
}

__device__ uint4 philox_block(sm_index position, unsigned int key_low, unsigned int key_high,
    unsigned int attempt = 0, unsigned int domain = 0)
{
    uint4 bits = make_uint4((unsigned int)position, (unsigned int)(position >> 32), attempt, domain);
    for (int round = 0; round < 10; ++round) {
        const unsigned int high0 = __umulhi(bits.x, 0xd2511f53u), low0 = bits.x * 0xd2511f53u;
        const unsigned int high1 = __umulhi(bits.z, 0xcd9e8d57u), low1 = bits.z * 0xcd9e8d57u;
        bits = make_uint4(high1 ^ bits.y ^ key_low, low1, high0 ^ bits.w ^ key_high, low0);
        key_low += 0x9e3779b9u;
        key_high += 0xbb67ae85u;
    }
    return bits;
}

__device__ float2 normal_pair(unsigned int first, unsigned int second)
{
    const float unit = 1.0f / 16777216.0f;
    const float radius = sqrtf(-2.0f * logf(((first >> 8) + 1) * unit));
    float sine, cosine;
    sincosf(6.2831853071795864769f * ((second >> 8) * unit), &sine, &cosine);
    return make_float2(radius * cosine, radius * sine);
}

template <bool Normal> __device__ void sample_random(const sm_random &args)
{
    const float unit = 1.0f / 16777216.0f;
    SM_GRID_LOOP(block, (args.count + 3) / 4) {
        const uint4 bits = philox_block(args.offset + block, args.key_low, args.key_high);
        float4 values;
        if (Normal) {
            const float2 a = normal_pair(bits.x, bits.y), b = normal_pair(bits.z, bits.w);
            values = make_float4(a.x, a.y, b.x, b.y);
        } else {
            values = make_float4((bits.x >> 8) * unit, (bits.y >> 8) * unit,
                (bits.z >> 8) * unit, (bits.w >> 8) * unit);
        }
        const sm_index item = block * 4;
        args.output[item] = values.x;
        if (item + 1 < args.count) args.output[item + 1] = values.y;
        if (item + 2 < args.count) args.output[item + 2] = values.z;
        if (item + 3 < args.count) args.output[item + 3] = values.w;
    }
}

extern "C" __global__ void sm_rand_kernel(const __grid_constant__ sm_random args)
{
    sample_random<false>(args);
}

extern "C" __global__ void sm_randn_kernel(const __grid_constant__ sm_random args)
{
    sample_random<true>(args);
}

__device__ sm_index random_word(sm_index position, unsigned int low, unsigned int high,
    unsigned int attempt, unsigned int domain)
{
    const uint4 bits = philox_block(position, low, high, attempt, domain);
    return ((sm_index)bits.y << 32) | bits.x;
}

__device__ double uniform53(const sm_random_distribution &args, sm_index index, unsigned int domain)
{
    return (random_word(args.offset + index, args.key_low, args.key_high, 0, domain) >> 11)
        * (1.0 / 9007199254740992.0);
}

__device__ bool bernoulli_coin(const sm_random_distribution &args, sm_index index, double p)
{
    unsigned int attempt = 0;
    while (p > 0) {
        const double scaled = p * 4294967296.0;
        const sm_index limit = (sm_index)scaled;
        const unsigned int word = (unsigned int)random_word(args.offset + index, args.key_low, args.key_high, attempt++, 3);
        if (word != limit) return word < limit;
        p = scaled - limit;
    }
    return false;
}

__device__ void write_random_index(void *output, sm_index index, sm_index value, int index64)
{
    if (index64) ((sm_index *)output)[index] = value;
    else ((unsigned int *)output)[index] = (unsigned int)value;
}

extern "C" __global__ void sm_randint_kernel(const __grid_constant__ sm_random_integer args)
{
    SM_GRID_LOOP(index, args.count) {
        const sm_index counter = args.offset + index;
        unsigned int attempt = 0;
        sm_index word;
        do {
            word = random_word(counter, args.key_low, args.key_high, attempt++, 2);
        } while (word < args.threshold);
        write_random_index(args.output, index, args.first + word % args.width, args.index64);
    }
}

extern "C" __global__ void sm_bernoulli_kernel(const __grid_constant__ sm_random_distribution args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    SM_GRID_LOOP(index, args.count) {
        const sm_index at = position(index, shape, shape + args.rank, args.rank);
        const float p = read_as_float(args.input, at, args.input_type);
        if (p >= 0 && p <= 1) ((unsigned char *)args.output)[index] = bernoulli_coin(args, index, p);
        else atomicExch(args.invalid, 1);
    }
}

extern "C" __global__ void sm_categorical_kernel(const __grid_constant__ sm_random_distribution args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    SM_GRID_LOOP(index, args.count) {
        const sm_index base = position(index / args.samples, shape, shape + args.rank, args.rank);
        double total = 0;
        sm_index last = 0;
        for (sm_index column = 0; column < args.width; ++column) {
            const float weight = read_as_float(args.input, base + column * args.stride, args.input_type);
            if (!(weight >= 0 && isfinite(weight))) { last = 0; break; }
            total += weight;
            if (weight > 0) last = column + 1;
        }
        if (last == 0) {
            atomicExch(args.invalid, 1);
            continue;
        }
        const double target = uniform53(args, index, 4) * total;
        double cumulative = 0;
        sm_index selected = last;
        for (sm_index column = 0; column < last; ++column) {
            cumulative += read_as_float(args.input, base + column * args.stride, args.input_type);
            if (cumulative > target) { selected = column + 1; break; }
        }
        write_random_index(args.output, index, selected, args.index64);
    }
}

extern "C" __global__ void sm_rope_tables_kernel(const __grid_constant__ sm_rope_tables args)
{
    const sm_index half = args.width / 2;
    SM_GRID_LOOP(i, args.count) {
        const sm_index row = i / half, pair = i % half;
        long long token = args.position_offset + (long long)row;
        if (args.positions) {
            const sm_index at = args.input_offset + row / args.time * args.batch_stride + row % args.time * args.time_stride;
            token = read_index(args.positions, at, args.index64);
        }
        // Match the CPU table generator by rounding only the finished coefficients.
        double frequency = pow((double)args.base, -(double)pair / (double)half);
        if (args.yarn) {
            const double span = args.yarn_high == args.yarn_low ? 0.001 : args.yarn_high - args.yarn_low;
            double ramp = ((double)pair - args.yarn_low) / span;
            if (ramp < 0.0) ramp = 0.0;
            else if (ramp > 1.0) ramp = 1.0;
            frequency = (frequency / args.yarn_factor) * ramp + frequency * (1.0 - ramp);
        }
        const double phase = args.yarn ? (double)token * frequency
            : ((double)token / (double)args.scaling) * frequency;
        double sine, cosine;
        sincos(phase, &sine, &cosine);
        const double attention = args.yarn ? args.attention_factor : 1.0;
        const sm_index output = row * args.width + pair;
        if (args.float64) {
            ((double *)args.output)[output] = cosine * attention;
            ((double *)args.output)[output + half] = sine * attention;
        } else {
            ((float *)args.output)[output] = (float)(cosine * attention);
            ((float *)args.output)[output + half] = (float)(sine * attention);
        }
    }
}

extern "C" __global__ void sm_copy_kernel(const __grid_constant__ sm_copy args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    const sm_index rank = args.rank;
    SM_GRID_LOOP(i, args.count) {
        const sm_index at = position(i, shape, shape + rank, rank);
        const sm_index source = args.scatter ? i : at;
        const sm_index destination = args.scatter ? at : i;
        copy_value(args.output, destination, args.input, source, args.source_type, args.target_type, args.invalid);
    }
}

template<bool strided>
__device__ sm_index sm_vector_cast_input(const sm_copy& args, sm_index start)
{
    if (!strided) return start;
    const sm_index* shape = args.metadata ? args.metadata : args.inline_metadata;
    return position(start, shape, shape + args.rank, args.rank);
}

template<bool strided>
__device__ void sm_vector_float32_to_bfloat16(const sm_copy& args)
{
    SM_GRID_LOOP(group, (args.count + 3) / 4) {
        const sm_index start = group * 4;
        if (start + 4 <= args.count) {
            const float4 value = ((const float4*)args.input)[sm_vector_cast_input<strided>(args, start) / 4];
            const unsigned int a = encode_bfloat16(value.x) | ((unsigned int)encode_bfloat16(value.y) << 16);
            const unsigned int b = encode_bfloat16(value.z) | ((unsigned int)encode_bfloat16(value.w) << 16);
            ((uint2*)args.output)[group] = uint2{a, b};
        } else {
            for (sm_index i = start; i < args.count; ++i)
                copy_value(args.output, i, args.input, i, sm_float32, sm_bfloat16, nullptr);
        }
    }
}

__device__ unsigned int sm_widen_bfloat16(unsigned short value)
{
    const unsigned int bits = (unsigned int)value << 16;
    // The generic cast widens through double, which quiets signaling NaNs.
    return (bits & 0x7fffffffU) > 0x7f800000U ? bits | 0x00400000U : bits;
}

template<bool strided>
__device__ void sm_vector_bfloat16_to_float32(const sm_copy& args)
{
    SM_GRID_LOOP(group, (args.count + 3) / 4) {
        const sm_index start = group * 4;
        if (start + 4 <= args.count) {
            const uint2 value = ((const uint2*)args.input)[sm_vector_cast_input<strided>(args, start) / 4];
            ((uint4*)args.output)[group] = uint4{
                sm_widen_bfloat16(value.x), sm_widen_bfloat16(value.x >> 16),
                sm_widen_bfloat16(value.y), sm_widen_bfloat16(value.y >> 16)};
        } else {
            for (sm_index i = start; i < args.count; ++i)
                copy_value(args.output, i, args.input, i, sm_bfloat16, sm_float32, nullptr);
        }
    }
}

extern "C" __global__ void sm_copy_float32_to_bfloat16(const __grid_constant__ sm_copy args)
{
    sm_vector_float32_to_bfloat16<false>(args);
}

extern "C" __global__ void sm_copy_float32_to_bfloat16_strided(const __grid_constant__ sm_copy args)
{
    sm_vector_float32_to_bfloat16<true>(args);
}

extern "C" __global__ void sm_copy_bfloat16_to_float32(const __grid_constant__ sm_copy args)
{
    sm_vector_bfloat16_to_float32<false>(args);
}

extern "C" __global__ void sm_copy_bfloat16_to_float32_strided(const __grid_constant__ sm_copy args)
{
    sm_vector_bfloat16_to_float32<true>(args);
}

extern "C" __global__ void sm_add_gradient_slice(const __grid_constant__ sm_gradient_slice args)
{
    SM_GRID_LOOP(i, args.count) {
        sm_index outer = i, destination = 0, source = 0;
        for (int axis = (int)args.rank - 1; axis > 0; --axis) {
            const sm_index next = outer / args.shape[axis];
            const sm_index coordinate = outer - next * args.shape[axis];
            destination += coordinate * args.destination_strides[axis];
            source += coordinate * args.source_strides[axis];
            outer = next;
        }
        destination += outer * args.destination_strides[0];
        source += outer * args.source_strides[0];
        args.destination[destination] = (double)args.destination[destination] + args.source[source];
    }
}

]==]
