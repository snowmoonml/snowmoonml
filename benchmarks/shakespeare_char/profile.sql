-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

.headers on
.mode column
SELECT COUNT(*) AS launches, ROUND(SUM(end - start) / 1e6, 3) AS gpu_ms,
       ROUND((MAX(end) - MIN(start)) / 1e6, 3) AS kernel_span_ms
FROM CUPTI_ACTIVITY_KIND_KERNEL;

SELECT names.value AS kernel, COUNT(*) AS launches, ROUND(SUM(k.end - k.start) / 1e6, 3) AS gpu_ms
FROM CUPTI_ACTIVITY_KIND_KERNEL AS k JOIN StringIds AS names ON k.shortName = names.id
GROUP BY k.shortName ORDER BY SUM(k.end - k.start) DESC LIMIT 12;

SELECT names.value AS api, COUNT(*) AS calls, ROUND(SUM(r.end - r.start) / 1e6, 3) AS cpu_ms
FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r JOIN StringIds AS names ON r.nameId = names.id
GROUP BY r.nameId ORDER BY SUM(r.end - r.start) DESC LIMIT 12;
