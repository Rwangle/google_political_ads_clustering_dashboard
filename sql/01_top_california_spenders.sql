-- Question: Who spends the most on political ads shown in California,
--           and how much of their US budget goes there?
-- Tables:   advertiser_geo_spend (one row per advertiser per state)
-- Skills:   CTE, conditional aggregation, window function (RANK)

WITH spend_by_advertiser AS (
    SELECT
        Advertiser_ID,
        MAX(Advertiser_Name) AS advertiser,
        SUM(CASE WHEN Country_Subdivision_Primary = 'CA' THEN Spend_USD ELSE 0 END) AS ca_spend,
        SUM(Spend_USD) AS us_spend
    FROM advertiser_geo_spend
    WHERE Country = 'US'
    GROUP BY Advertiser_ID
)
SELECT
    RANK() OVER (ORDER BY ca_spend DESC) AS ca_rank,
    advertiser,
    ca_spend,
    ROUND(100.0 * ca_spend / us_spend, 1) AS pct_of_us_spend
FROM spend_by_advertiser
WHERE ca_spend > 0
ORDER BY ca_rank
LIMIT 10;
