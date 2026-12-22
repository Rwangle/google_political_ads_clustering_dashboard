-- Question: Do the three spending tables agree with each other?
-- Tables:   advertiser_stats, weekly_spend, advertiser_geo_spend
-- Skills:   UNION ALL, reconciling totals across sources
-- Why:      Run this before trusting the other queries.

WITH us AS (
    SELECT Advertiser_ID, Spend_USD FROM advertiser_stats WHERE Regions = 'US'
),
totals AS (
    SELECT 'advertiser_stats' AS source, SUM(Spend_USD) AS total_spend FROM us
    UNION ALL
    SELECT 'weekly_spend', SUM(w.Spend_USD)
    FROM weekly_spend AS w JOIN us ON us.Advertiser_ID = w.Advertiser_ID
    UNION ALL
    SELECT 'advertiser_geo_spend', SUM(Spend_USD)
    FROM advertiser_geo_spend WHERE Country = 'US'
)
SELECT
    source,
    total_spend,
    ROUND(100.0 * total_spend / (SELECT SUM(Spend_USD) FROM us) - 100, 2) AS pct_diff_from_stats
FROM totals;
