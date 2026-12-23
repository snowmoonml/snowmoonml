-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local declarations = [[
typedef struct {
    sm_index *output;
    const void *predictions, *targets, *mask;
    sm_index samples, classes, k;
    long long ignore;
    int predictions64, targets64, mask_type, has_ignore, iou;
} sm_classification;
]]

local kernels = [[
__device__ long long metric_index(const void *source, bool wide, sm_index index)
{
    return wide ? ((const long long *)source)[index] : ((const int *)source)[index];
}

extern "C" __global__ void sm_classification_counts(const __grid_constant__ sm_classification args)
{
    sm_index included = 0, hits = 0;
    bool bad = false;
    SM_GRID_LOOP(row, args.samples) {
        const long long label = metric_index(args.targets, args.targets64, row);
        if (args.has_ignore && label == args.ignore) continue;
        if (args.mask && read_as_float(args.mask, row, args.mask_type) == 0.0f) continue;

        bool match = false, invalid = label < 1 || (sm_index)label > args.classes;
        const sm_index first = row * args.k;
        for (sm_index i = first; i < first + args.k; ++i) {
            const long long id = metric_index(args.predictions, args.predictions64, i);
            invalid = invalid || id < 1 || (sm_index)id > args.classes;
            match = match || id == label;
        }
        if (invalid) {
            bad = true;
            continue;
        }
        ++included;
        if (args.iou) {
            const sm_index truth = label - 1;
            atomicAdd(args.output + 2 + truth, 1ULL);
            for (sm_index i = first; i < first + args.k; ++i) {
                const sm_index predicted = metric_index(args.predictions, args.predictions64, i) - 1;
                atomicAdd(args.output + 2 + args.classes + predicted, 1ULL);
            }
            if (match) atomicAdd(args.output + 2 + 2 * args.classes + truth, 1ULL);
        } else if (match) {
            ++hits;
        }
    }
    if (bad) atomicOr(args.output, 1ULL);
    if (included) atomicAdd(args.output + 1, included);
    if (hits) atomicAdd(args.output + 2, hits);
}
]]

return { declarations = declarations, kernels = kernels }
