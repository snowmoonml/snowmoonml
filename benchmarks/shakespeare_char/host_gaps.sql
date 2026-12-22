-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

.headers on
.mode tabs

-- Consider the idle interval only up to the start of the next correlated CUDA call.
CREATE TEMP TABLE gaps AS
WITH device_work AS (
    SELECT start, end, globalPid, correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL
    UNION ALL
    SELECT start, end, globalPid, correlationId FROM CUPTI_ACTIVITY_KIND_MEMCPY
    UNION ALL
    SELECT start, end, globalPid, correlationId FROM CUPTI_ACTIVITY_KIND_MEMSET
), work_with_previous_end AS (
    SELECT *, MAX(end) OVER (PARTITION BY globalPid ORDER BY start, end
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior_end
    FROM device_work
), correlated AS (
    SELECT work.start, work.prior_end, api.globalTid,
        MIN(work.start, api.start) AS before_call,
        ROW_NUMBER() OVER (PARTITION BY work.globalPid, work.correlationId, work.start, work.end
            ORDER BY api.start) AS call_order
    FROM work_with_previous_end AS work
    LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS api ON api.correlationId = work.correlationId
        AND (api.globalTid >> 24) = (work.globalPid >> 24)
    WHERE work.start - work.prior_end >= 100000
)
SELECT start, prior_end, globalTid, before_call FROM correlated WHERE call_order = 1;

CREATE TEMP TABLE host_ranges AS
SELECT COALESCE(n.text, labels.value) AS region, n.start, n.end, n.globalTid
FROM NVTX_EVENTS AS n LEFT JOIN StringIds AS labels ON labels.id = n.textId
WHERE region GLOB 'sm.host.*' AND n.end > n.start;

CREATE TEMP TABLE overlap AS
SELECT gaps.rowid AS gap, host.region, host.start AS range_start, host.end AS range_end,
    MAX(host.start, gaps.prior_end) AS start, MIN(host.end, gaps.before_call) AS end
FROM host_ranges AS host JOIN gaps ON gaps.globalTid = host.globalTid
    AND gaps.before_call > gaps.prior_end
    AND host.start < gaps.before_call AND host.end > gaps.prior_end;

-- Count nested ranges once, assigning each slice to the innermost range.
CREATE TEMP TABLE attributed AS
WITH boundaries AS (
    SELECT gap, start AS time FROM overlap UNION SELECT gap, end FROM overlap
    UNION SELECT rowid, prior_end FROM gaps WHERE before_call > prior_end
    UNION SELECT rowid, before_call FROM gaps WHERE before_call > prior_end
), slices AS (
    SELECT gap, time AS start, LEAD(time) OVER (PARTITION BY gap ORDER BY time) AS end
    FROM boundaries
)
SELECT COALESCE((SELECT region FROM overlap WHERE overlap.gap = slices.gap
    AND overlap.start <= slices.start AND overlap.end >= slices.end
    ORDER BY range_start DESC, range_end LIMIT 1), 'unmarked') AS region,
    end - start AS ns
FROM slices WHERE end IS NOT NULL;

SELECT COUNT(*) AS gaps_at_least_100us, COUNT(globalTid) AS correlated_gaps,
    ROUND(SUM(start - prior_end) / 1e6, 3) AS gap_ms,
    ROUND(SUM(MAX(0, before_call - prior_end)) / 1e6, 3) AS before_next_cuda_call_ms
FROM gaps;

SELECT region, COUNT(*) AS ranges, ROUND(SUM(end - start) / 1e6, 3) AS total_ms,
    ROUND(COALESCE((SELECT SUM(ns) FROM attributed WHERE attributed.region = host_ranges.region), 0) / 1e6, 3)
        AS before_next_cuda_call_ms
FROM host_ranges GROUP BY region
UNION ALL
SELECT 'unmarked', NULL, NULL, ROUND(COALESCE(SUM(ns), 0) / 1e6, 3)
FROM attributed WHERE region = 'unmarked'
ORDER BY before_next_cuda_call_ms DESC;

WITH microbatches AS (
    SELECT start, globalTid, LEAD(start) OVER (PARTITION BY globalTid ORDER BY start) AS next_start
    FROM host_ranges WHERE region = 'sm.host.input_staging'
), collections AS (
    SELECT gc.start, gc.end, gc.globalTid, batch.start AS batch_start,
        EXISTS (SELECT 1 FROM host_ranges AS publish WHERE publish.region = 'sm.host.publish_gradients'
            AND publish.globalTid = gc.globalTid AND publish.start >= batch.start AND publish.end <= gc.start)
            AS after_publish
    FROM host_ranges AS gc JOIN microbatches AS batch ON gc.globalTid = batch.globalTid
        AND gc.start >= batch.start AND (gc.start < batch.next_start OR batch.next_start IS NULL)
    WHERE gc.region = 'sm.host.lua_gc'
), measured AS (
    SELECT after_publish, end - start AS duration,
        ROW_NUMBER() OVER (PARTITION BY globalTid, batch_start, after_publish ORDER BY start) AS occurrence,
        COALESCE((SELECT SUM(MIN(gc.end, gaps.before_call) - MAX(gc.start, gaps.prior_end))
            FROM gaps WHERE gaps.globalTid = gc.globalTid AND gaps.before_call > gaps.prior_end
                AND gc.start < gaps.before_call AND gc.end > gaps.prior_end), 0) AS idle
    FROM collections AS gc
)
SELECT CASE after_publish WHEN 0 THEN 'before gradients' ELSE 'after gradients' END AS collection,
    occurrence, COUNT(*) AS ranges, ROUND(SUM(duration) / 1e6, 3) AS total_ms,
    ROUND(SUM(idle) / 1e6, 3) AS before_next_cuda_call_ms
FROM measured GROUP BY after_publish, occurrence ORDER BY after_publish, occurrence;
