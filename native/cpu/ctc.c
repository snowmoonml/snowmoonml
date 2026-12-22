// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#include <math.h>
#include <pthread.h>
#include <stddef.h>

static double log_add(double a, double b) {
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    if (a < b) {
        double swap = a;
        a = b;
        b = swap;
    }
    return a + log(1.0 + exp(b - a));
}

static void alignment_bounds(size_t frames, size_t states, const size_t *skip, size_t *first, size_t *last) {
    size_t low = states > 1 ? states - 2 : 0;
    size_t high = states > 1 ? 1 : 0;
    for (size_t frame = 0; frame < frames; ++frame) {
        first[frames - frame - 1] = low;
        last[frame] = high;
        if (low > 0) low -= skip[low] ? 2 : 1;
        if (high + 2 < states && skip[high + 2]) high += 2;
        else if (high + 1 < states) ++high;
    }
}

static double forward(size_t frames, size_t classes, size_t states, const size_t *labels,
                      const size_t *skip, const size_t *first, const size_t *last,
                      const double *probabilities, double *alpha) {
    for (size_t index = 0; index < frames * states; ++index) alpha[index] = -INFINITY;
    for (size_t state = first[0]; state <= last[0]; ++state) alpha[state] = probabilities[labels[state]];

    for (size_t frame = 1; frame < frames; ++frame) {
        const double *previous = alpha + (frame - 1) * states;
        const double *emissions = probabilities + frame * classes;
        double *current = alpha + frame * states;
        for (size_t state = first[frame]; state <= last[frame]; ++state) {
            double path = previous[state];
            if (state > 0) path = log_add(path, previous[state - 1]);
            if (skip[state]) path = log_add(path, previous[state - 2]);
            current[state] = path + emissions[labels[state]];
        }
    }
    size_t final = frames * states - 1;
    return states > 1 ? log_add(alpha[final], alpha[final - 1]) : alpha[final];
}

static void differentiate(size_t frames, size_t classes, size_t states, const size_t *labels,
                          const size_t *skip, const size_t *first, const size_t *last,
                          const double *probabilities, const double *alpha, double likelihood,
                          double *earlier, double *later, double *posterior, double *derivatives) {
    for (size_t state = 0; state < states; ++state) later[state] = states - state <= 2 ? 0.0 : -INFINITY;
    for (size_t frame = frames; frame-- > 0;) {
        const double *emissions = probabilities + frame * classes;
        const double *prefix = alpha + frame * states;
        double *target = derivatives + frame * classes;
        size_t low = first[frame], high = last[frame];
        for (size_t label = 0; label < classes; ++label) posterior[label] = 0.0;
        for (size_t state = low; state <= high; ++state) {
            size_t label = labels[state];
            double suffix = later[state];
            posterior[label] += exp(prefix[state] + suffix - likelihood);
            later[state] = suffix + emissions[label];
        }
        for (size_t label = 0; label < classes; ++label) target[label] = exp(emissions[label]) - posterior[label];
        if (frame == 0) break;

        // Only the two neighboring states on either side of the active band can be read.
        size_t begin = low >= 2 ? low - 2 : 0;
        for (size_t state = begin; state < low; ++state) later[state] = -INFINITY;
        for (size_t state = high + 1; state < states && state <= high + 2; ++state) later[state] = -INFINITY;
        for (size_t state = first[frame - 1]; state <= last[frame - 1]; ++state) {
            double path = later[state];
            if (state + 1 < states) path = log_add(path, later[state + 1]);
            if (state + 2 < states && skip[state + 2]) path = log_add(path, later[state + 2]);
            earlier[state] = path;
        }
        double *swap = earlier;
        earlier = later;
        later = swap;
    }
}

// Lua validates the sequence and owns the input, workspace, and output buffers.
double snowmoon_ctc_align_v1(size_t frames, size_t classes, size_t states,
                             const double *probabilities, size_t *indices,
                             double *work, double *derivatives) {
    const size_t *labels = indices;
    const size_t *skip = indices + states;
    size_t *first = indices + 2 * states;
    size_t *last = first + frames;
    alignment_bounds(frames, states, skip, first, last);
    double likelihood = forward(frames, classes, states, labels, skip, first, last, probabilities, work);
    if (derivatives && likelihood > -INFINITY) {
        double *earlier = work + frames * states;
        double *later = earlier + states;
        double *posterior = later + states;
        differentiate(frames, classes, states, labels, skip, first, last, probabilities,
                      work, likelihood, earlier, later, posterior, derivatives);
    }
    return likelihood;
}

struct snowmoon_ctc_job_v1 {
    size_t frames, classes, states;
    const double *probabilities;
    size_t *indices;
    double *work, *derivatives;
    double likelihood;
};

struct worker {
    pthread_t thread;
    int started;
};

size_t snowmoon_ctc_worker_bytes_v1(void) {
    return sizeof(struct worker);
}

static void *align_job(void *argument) {
    struct snowmoon_ctc_job_v1 *job = argument;
    job->likelihood = snowmoon_ctc_align_v1(job->frames, job->classes, job->states,
        job->probabilities, job->indices, job->work, job->derivatives);
    return NULL;
}

void snowmoon_ctc_align_group_v1(struct snowmoon_ctc_job_v1 *jobs, size_t count, void *workspace) {
    struct worker *workers = workspace;
    if (count == 0) return;
    for (size_t slot = 1; slot < count; ++slot) {
        struct worker *worker = workers + slot - 1;
        worker->started = pthread_create(&worker->thread, NULL, align_job, jobs + slot) == 0;
    }
    align_job(jobs);
    for (size_t slot = 1; slot < count; ++slot) {
        struct worker *worker = workers + slot - 1;
        if (worker->started) pthread_join(worker->thread, NULL);
        else align_job(jobs + slot);
    }
}
