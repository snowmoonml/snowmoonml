-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

.headers on
.mode tabs

-- Use the nested backward ranges to avoid counting the outer backward range twice.
WITH phases AS (
    SELECT n.rowid AS phase_id, COALESCE(n.text, label.value) AS phase, n.start, n.end, n.globalTid
    FROM NVTX_EVENTS AS n LEFT JOIN StringIds AS label ON label.id = n.textId
    WHERE phase IN ('sm.host.forward', 'sm.host.backward.rules', 'sm.host.backward.publish', 'sm.host.optimizer')
        AND n.end > n.start
), calls AS (
    SELECT phase_id, names.value AS name,
        MAX(api.start, phases.start) AS start, MIN(api.end, phases.end) AS end
    FROM phases JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS api
        ON api.globalTid = phases.globalTid AND api.start < phases.end AND api.end > phases.start
    JOIN StringIds AS names ON names.id = api.nameId
), intervals AS (
    SELECT phase_id, start, end, 'all' AS kind FROM calls
    UNION ALL
    SELECT phase_id, start, end, 'launch' FROM calls WHERE name GLOB '*LaunchKernel*'
), ordered AS (
    SELECT *, MAX(end) OVER (PARTITION BY phase_id, kind ORDER BY start, end
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior_end
    FROM intervals
), api_time AS (
    SELECT phase_id, kind, COUNT(*) AS calls,
        SUM(MAX(0, end - MAX(start, COALESCE(prior_end, start)))) AS ns
    FROM ordered GROUP BY phase_id, kind
)
SELECT phases.phase, COUNT(*) AS updates, SUM(COALESCE(launch.calls, 0)) AS launch_calls,
    ROUND(AVG(phases.end - phases.start) / 1e6, 4) AS host_ms_per_update,
    ROUND(AVG(COALESCE(launch.ns, 0)) / 1e6, 4) AS launch_api_ms_per_update,
    ROUND(AVG(COALESCE(all_api.ns, 0)) / 1e6, 4) AS all_cuda_api_ms_per_update,
    ROUND(AVG(phases.end - phases.start - COALESCE(all_api.ns, 0)) / 1e6, 4) AS outside_cuda_api_ms_per_update
FROM phases LEFT JOIN api_time AS launch ON launch.phase_id = phases.phase_id AND launch.kind = 'launch'
LEFT JOIN api_time AS all_api ON all_api.phase_id = phases.phase_id AND all_api.kind = 'all'
GROUP BY phases.phase ORDER BY phases.phase;

WITH backward AS (
    SELECT n.start, n.end, n.globalTid FROM NVTX_EVENTS AS n
    LEFT JOIN StringIds AS label ON label.id = n.textId
    WHERE COALESCE(n.text, label.value) = 'sm.host.backward.rules' AND n.end > n.start
), kernels AS (
    SELECT names.value AS kernel, k.end - k.start AS ns
    FROM CUPTI_ACTIVITY_KIND_KERNEL AS k JOIN StringIds AS names ON names.id = k.shortName
    WHERE EXISTS (
        SELECT 1 FROM CUPTI_ACTIVITY_KIND_RUNTIME AS api JOIN backward
            ON backward.globalTid = api.globalTid AND api.start >= backward.start AND api.start < backward.end
        WHERE api.correlationId = k.correlationId AND (api.globalTid >> 24) = (k.globalPid >> 24)
    )
)
SELECT kernel, COUNT(*) AS launches, ROUND(AVG(ns) / 1e3, 3) AS mean_kernel_us,
    ROUND(SUM(ns) / 1e6, 3) AS total_kernel_ms
FROM kernels GROUP BY kernel ORDER BY launches DESC LIMIT 10;
