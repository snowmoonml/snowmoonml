-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

.headers on
.mode column
SELECT COUNT(*) AS launches, ROUND(SUM(k.end - k.start) / 1e6, 3) AS kernel_ms,
       ROUND((MAX(k.end) - MIN(k.start)) / 1e6, 3) AS kernel_span_ms,
       SUM(names.value LIKE '%bf16gemm%') AS bf16_gemms
FROM CUPTI_ACTIVITY_KIND_KERNEL AS k JOIN StringIds AS names ON k.demangledName = names.id;

WITH work AS (
    SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL
    UNION ALL SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY
), intervals AS (
    SELECT *, MAX(end) OVER (ORDER BY start, end ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS previous_end
    FROM work
), duration AS (
    SELECT MAX(end) - MIN(start) AS span,
           SUM(MAX(0, end - MAX(start, COALESCE(previous_end, start)))) AS active
    FROM intervals
)
SELECT ROUND(span / 1e6, 3) AS device_span_ms, ROUND(active / 1e6, 3) AS kernels_or_copies_ms,
       ROUND((span - active) / 1e6, 3) AS gaps_ms
FROM duration;

SELECT CASE WHEN demangled.value LIKE '%bf16gemm%' THEN 'BF16 GEMM' ELSE names.value END AS kernel,
       COUNT(*) AS launches, ROUND(SUM(k.end - k.start) / 1e6, 3) AS gpu_ms
FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
JOIN StringIds AS names ON k.shortName = names.id
JOIN StringIds AS demangled ON k.demangledName = demangled.id
GROUP BY kernel ORDER BY SUM(k.end - k.start) DESC LIMIT 12;

SELECT names.value AS pointwise_kernel, COUNT(*) AS launches, ROUND(SUM(k.end - k.start) / 1e6, 3) AS gpu_ms
FROM CUPTI_ACTIVITY_KIND_KERNEL AS k JOIN StringIds AS names ON k.shortName = names.id
WHERE names.value GLOB 'sm_*pointwise_kernel'
GROUP BY k.shortName ORDER BY SUM(k.end - k.start) DESC;

SELECT names.value AS host_api, COUNT(*) AS calls, ROUND(SUM(r.end - r.start) / 1e6, 3) AS host_ms
FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r JOIN StringIds AS names ON r.nameId = names.id
WHERE names.value LIKE '%LaunchKernel%' OR names.value LIKE '%Synchronize%'
   OR names.value LIKE '%Memcpy%' OR names.value LIKE '%Malloc%'
GROUP BY r.nameId ORDER BY SUM(r.end - r.start) DESC;

SELECT kinds.label AS copy_kind, COUNT(*) AS copies, SUM(m.bytes) AS bytes,
       ROUND(SUM(m.end - m.start) / 1e6, 3) AS gpu_ms
FROM CUPTI_ACTIVITY_KIND_MEMCPY AS m JOIN ENUM_CUDA_MEMCPY_OPER AS kinds ON m.copyKind = kinds.id
GROUP BY m.copyKind ORDER BY SUM(m.bytes) DESC;

WITH readbacks AS (
    SELECT (SELECT names.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS k JOIN StringIds AS names ON names.id = k.shortName
            WHERE k.end <= m.start AND k.streamId = m.streamId
            ORDER BY k.end DESC LIMIT 1) AS preceding_kernel
    FROM CUPTI_ACTIVITY_KIND_MEMCPY AS m JOIN ENUM_CUDA_MEMCPY_OPER AS kinds ON m.copyKind = kinds.id
    WHERE kinds.label = 'Device-to-Host'
)
SELECT COALESCE(preceding_kernel, '(none)') AS preceding_kernel, COUNT(*) AS readbacks
FROM readbacks GROUP BY preceding_kernel ORDER BY COUNT(*) DESC;
