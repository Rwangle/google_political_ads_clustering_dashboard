-- Question: How do the four advertiser types differ in budget and ad format?
-- Tables:   ca_advertiser_features (created by run_pipeline.py)
-- Skills:   median with window functions (SQLite has no MEDIAN), JOIN on CTEs

WITH clean AS (
    SELECT kmeans_archetype AS strategy, total_spend, ca_ad_count, pct_video, pct_image, pct_text
    FROM ca_advertiser_features
    WHERE is_outlier = 0
),
ordered AS (
    SELECT
        strategy,
        total_spend,
        ROW_NUMBER() OVER (PARTITION BY strategy ORDER BY total_spend) AS rn,
        COUNT(*)     OVER (PARTITION BY strategy) AS n
    FROM clean
),
medians AS (
    SELECT strategy, AVG(total_spend) AS median_spend
    FROM ordered
    WHERE rn IN ((n + 1) / 2, (n + 2) / 2)    -- middle row, or the middle two
    GROUP BY strategy
)
SELECT
    c.strategy,
    COUNT(*)                          AS advertisers,
    SUM(c.ca_ad_count)                AS ca_ads,
    CAST(m.median_spend AS INTEGER)   AS median_total_spend,
    ROUND(100 * AVG(c.pct_video), 0)  AS avg_pct_video,
    ROUND(100 * AVG(c.pct_image), 0)  AS avg_pct_image,
    ROUND(100 * AVG(c.pct_text), 0)   AS avg_pct_text
FROM clean AS c
JOIN medians AS m ON m.strategy = c.strategy
GROUP BY c.strategy, m.median_spend
ORDER BY advertisers DESC;
