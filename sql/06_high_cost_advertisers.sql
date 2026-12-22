-- Question: Who pays far more per impression than similar advertisers?
-- Tables:   ca_advertiser_features
-- Skills:   comparing each row with its group average using a window function
-- Note:     Cost per impression is an estimate. Google reports each ad's spend
--           and impressions as ranges, so the pipeline uses the middle of each.

WITH compared AS (
    SELECT
        Advertiser_Name AS advertiser,
        kmeans_archetype AS strategy,
        ca_ad_count,
        avg_cpi,
        AVG(avg_cpi) OVER (PARTITION BY kmeans_cluster) AS group_avg_cpi
    FROM ca_advertiser_features
    WHERE ca_ad_count >= 20         -- skip advertisers with too few ads to judge
)
SELECT
    advertiser,
    ca_ad_count,
    ROUND(avg_cpi, 2)                 AS est_cost_per_impression,
    ROUND(group_avg_cpi, 2)           AS group_average,
    ROUND(avg_cpi / group_avg_cpi, 1) AS times_group_average
FROM compared
ORDER BY times_group_average DESC
LIMIT 10;
