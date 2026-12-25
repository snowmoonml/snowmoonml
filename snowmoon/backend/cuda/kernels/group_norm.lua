-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return [==[
__device__ void sm_group_norm_stats(const sm_group_norm_affine &args, sm_index batch, sm_index group,
    float *mean_output, float *divisor_output)
{
    const sm_index first_channel = group * args.channels_per_group;
    const sm_index elements = args.before * args.channels_per_group * args.after;
    double sum = 0;
    for (sm_index p = 0; p < args.before; ++p) {
        for (sm_index local = 0; local < args.channels_per_group; ++local) {
            const sm_index channel = first_channel + local;
            const sm_index base = ((batch * args.before + p) * args.channels + channel) * args.after;
            for (sm_index q = 0; q < args.after; ++q) sum += args.input[base + q];
        }
    }
    const float mean = (float)(sum / elements);
    *mean_output = mean;
    double squares = 0;
    for (sm_index p = 0; p < args.before; ++p) {
        for (sm_index local = 0; local < args.channels_per_group; ++local) {
            const sm_index channel = first_channel + local;
            const sm_index base = ((batch * args.before + p) * args.channels + channel) * args.after;
            for (sm_index q = 0; q < args.after; ++q) {
                const float centered = args.input[base + q] - mean;
                const float square = centered * centered;
                squares += square;
            }
        }
    }
    *divisor_output = sqrtf((float)(squares / elements) + args.epsilon);
}

extern "C" __global__ void sm_group_norm_affine_forward(sm_group_norm_affine args)
{
    SM_GRID_LOOP(task, args.batch * args.groups) {
        const sm_index batch = task / args.groups;
        const sm_index group = task % args.groups;
        float mean, divisor;
        sm_group_norm_stats(args, batch, group, &mean, &divisor);
        const sm_index first_channel = group * args.channels_per_group;
        for (sm_index p = 0; p < args.before; ++p) {
            for (sm_index local = 0; local < args.channels_per_group; ++local) {
                const sm_index channel = first_channel + local;
                const sm_index base = ((batch * args.before + p) * args.channels + channel) * args.after;
                const float scale = args.weight ? args.weight[channel] : 1.0f;
                const float offset = args.bias ? args.bias[channel] : 0.0f;
                for (sm_index q = 0; q < args.after; ++q) {
                    const float centered = args.input[base + q] - mean;
                    const float normalized = centered / divisor;
                    args.output[base + q] = normalized * scale + offset;
                }
            }
        }
    }
}

extern "C" __global__ void sm_group_norm_affine_backward_input(sm_group_norm_affine args)
{
    SM_GRID_LOOP(task, args.batch * args.groups) {
        const sm_index batch = task / args.groups;
        const sm_index group = task % args.groups;
        float mean, divisor;
        sm_group_norm_stats(args, batch, group, &mean, &divisor);
        const sm_index first_channel = group * args.channels_per_group;
        const sm_index elements = args.before * args.channels_per_group * args.after;
        double sum_dy = 0, sum_dyn = 0;
        for (sm_index p = 0; p < args.before; ++p) {
            for (sm_index local = 0; local < args.channels_per_group; ++local) {
                const sm_index channel = first_channel + local;
                const sm_index base = ((batch * args.before + p) * args.channels + channel) * args.after;
                const float scale = args.weight ? args.weight[channel] : 1.0f;
                for (sm_index q = 0; q < args.after; ++q) {
                    const sm_index index = base + q;
                    const float centered = args.input[index] - mean;
                    const float normalized = centered / divisor;
                    const float dy = args.gradient[index] * scale;
                    sum_dy += dy;
                    const float product = dy * normalized;
                    sum_dyn += product;
                }
            }
        }
        const float mean_dy = (float)(sum_dy / elements);
        const float mean_dyn = (float)(sum_dyn / elements);
        for (sm_index p = 0; p < args.before; ++p) {
            for (sm_index local = 0; local < args.channels_per_group; ++local) {
                const sm_index channel = first_channel + local;
                const sm_index base = ((batch * args.before + p) * args.channels + channel) * args.after;
                const float scale = args.weight ? args.weight[channel] : 1.0f;
                for (sm_index q = 0; q < args.after; ++q) {
                    const sm_index index = base + q;
                    const float centered = args.input[index] - mean;
                    const float normalized = centered / divisor;
                    const float dy = args.gradient[index] * scale;
                    const float value = dy - mean_dy - normalized * mean_dyn;
                    args.input_gradient[index] = value / divisor;
                }
            }
        }
    }
}

extern "C" __global__ void sm_group_norm_affine_backward_weight(sm_group_norm_affine args)
{
    SM_GRID_LOOP(channel, args.channels) {
        const sm_index group = channel / args.channels_per_group;
        double weight_total = 0, bias_total = 0;
        for (sm_index batch = 0; batch < args.batch; ++batch) {
            float mean, divisor;
            const sm_index first_channel = group * args.channels_per_group;
            const sm_index elements = args.before * args.channels_per_group * args.after;
            double sum = 0, squares = 0;
            for (sm_index p = 0; p < args.before; ++p) {
                for (sm_index local = 0; local < args.channels_per_group; ++local) {
                    const sm_index member = first_channel + local;
                    const sm_index base = ((batch * args.before + p) * args.channels + member) * args.after;
                    for (sm_index q = 0; q < args.after; ++q) sum += args.input[base + q];
                }
            }
            mean = (float)(sum / elements);
            for (sm_index p = 0; p < args.before; ++p) {
                for (sm_index local = 0; local < args.channels_per_group; ++local) {
                    const sm_index member = first_channel + local;
                    const sm_index base = ((batch * args.before + p) * args.channels + member) * args.after;
                    for (sm_index q = 0; q < args.after; ++q) {
                        const float centered = args.input[base + q] - mean;
                        const float square = centered * centered;
                        squares += square;
                    }
                }
            }
            divisor = sqrtf((float)(squares / elements) + args.epsilon);
            for (sm_index p = 0; p < args.before; ++p) {
                const sm_index base = ((batch * args.before + p) * args.channels + channel) * args.after;
                for (sm_index q = 0; q < args.after; ++q) {
                    const sm_index index = base + q;
                    const float centered = args.input[index] - mean;
                    const float normalized = centered / divisor;
                    const float g = args.gradient[index];
                    const float product = g * normalized;
                    weight_total += product;
                    bias_total += g;
                }
            }
        }
        args.weight_gradient[channel] = (float)weight_total;
        args.bias_gradient[channel] = (float)bias_total;
    }
}
]==]
