-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Radix-2 FFT with precomputed bit reversal and butterfly coefficients.
return function(size)
    local reordered, stages = { 1 }, {}
    local half = 1
    while half < size do
        local cosine, sine = {}, {}
        for k = 0, half - 1 do
            reordered[half + k + 1] = reordered[k + 1] * 2
            reordered[k + 1] = reordered[k + 1] * 2 - 1
            local angle = -math.pi * k / half
            cosine[k + 1], sine[k + 1] = math.cos(angle), math.sin(angle)
        end
        stages[#stages + 1] = { half = half, cosine = cosine, sine = sine }
        half = half * 2
    end

    return function(samples, start, window, real, imaginary)
        for i = 1, size do
            local sample = reordered[i]
            real[i] = (samples[start + sample - 1] or 0) * (window[sample] or 0)
            imaginary[i] = 0
        end
        for _, stage in ipairs(stages) do
            local width = stage.half
            for base = 1, size, 2 * width do
                for k = 1, width do
                    local low = base + k - 1
                    local high = low + width
                    local cosine, sine = stage.cosine[k], stage.sine[k]
                    local re = real[high] * cosine - imaginary[high] * sine
                    local im = real[high] * sine + imaginary[high] * cosine
                    real[high], imaginary[high] = real[low] - re, imaginary[low] - im
                    real[low], imaginary[low] = real[low] + re, imaginary[low] + im
                end
            end
        end
        for i = 1, size / 2 + 1 do
            real[i] = (real[i] ^ 2 + imaginary[i] ^ 2) / size
        end
    end
end
