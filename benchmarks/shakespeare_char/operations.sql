-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

.headers on
.mode column
CREATE TEMP TABLE attributed AS
SELECT COALESCE((SELECT COALESCE(n.text, label.value)
                 FROM NVTX_EVENTS AS n LEFT JOIN StringIds AS label ON label.id = n.textId
                 WHERE n.globalTid = launch.globalTid AND n.start <= launch.start AND n.end >= launch.end
                   AND COALESCE(n.text, label.value) LIKE 'sm.%'
                 ORDER BY n.start DESC LIMIT 1), 'unmarked forward or update') AS region,
       names.value AS kernel, k.end - k.start AS elapsed
FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
JOIN StringIds AS names ON k.shortName = names.id
JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS launch ON launch.correlationId = k.correlationId
    AND (launch.globalTid >> 24) = (k.globalPid >> 24);

SELECT region, COUNT(*) AS launches, ROUND(SUM(elapsed) / 1e6, 3) AS gpu_ms
FROM attributed GROUP BY region ORDER BY SUM(elapsed) DESC;

SELECT region, kernel, COUNT(*) AS launches, ROUND(SUM(elapsed) / 1e6, 3) AS gpu_ms
FROM attributed WHERE region LIKE 'sm.%' GROUP BY region, kernel ORDER BY SUM(elapsed) DESC LIMIT 30;
