-- Question: Is California political ad spending spread out, or do a few
--           advertisers dominate?
-- Tables:   advertiser_geo_spend
-- Skills:   NTILE, running total with a window function
-- Note:     Google rounds spending to the nearest $100, so the smallest
--           advertisers all show as $100.

WITH ca_spend AS (
    SELECT Advertiser_ID, SUM(Spend_USD) AS spend
    FROM advertiser_geo_spend
    WHERE Country = 'US'
      AND Country_Subdivision_Primary = 'CA'
    GROUP BY Advertiser_ID
    HAVING SUM(Spend_USD) > 0
),
deciles AS (
    SELECT spend, NTILE(10) OVER (ORDER BY spend DESC) AS decile
    FROM ca_spend
)
SELECT
    decile,                                   -- 1 = biggest spenders
    COUNT(*)   AS advertisers,
    MIN(spend) AS smallest_spend,
    SUM(spend) AS total_spend,
    ROUND(100.0 * SUM(spend) / (SELECT SUM(spend) FROM ca_spend), 1) AS pct_of_total,
    ROUND(100.0 * SUM(SUM(spend)) OVER (ORDER BY decile)
          / (SELECT SUM(spend) FROM ca_spend), 1) AS cumulative_pct
FROM deciles
GROUP BY decile
ORDER BY decile;
