-- Question: Which advertisers made the biggest week-over-week jumps in spending?
-- Tables:   weekly_spend, advertiser_stats
-- Skills:   LAG, ROW_NUMBER (top row per group)
-- Note:     A jump counts only when the previous row is exactly one week earlier,
--           so launches after a break in spending are not included.

WITH changes AS (
    SELECT
        w.Advertiser_ID,
        w.Advertiser_Name,
        w.Week_Start_Date,
        w.Spend_USD,
        LAG(w.Spend_USD)       OVER adv AS prev_spend,
        LAG(w.Week_Start_Date) OVER adv AS prev_week
    FROM weekly_spend AS w
    JOIN advertiser_stats AS a ON a.Advertiser_ID = w.Advertiser_ID
    WHERE a.Regions = 'US'
    WINDOW adv AS (PARTITION BY w.Advertiser_ID ORDER BY w.Week_Start_Date)
),
ranked AS (
    SELECT
        *,
        Spend_USD - prev_spend AS jump,
        ROW_NUMBER() OVER (PARTITION BY Advertiser_ID ORDER BY Spend_USD - prev_spend DESC) AS rn
    FROM changes
    WHERE julianday(Week_Start_Date) - julianday(prev_week) = 7
)
SELECT
    Advertiser_Name AS advertiser,
    Week_Start_Date AS week_of,
    prev_spend,
    Spend_USD       AS spend,
    jump
FROM ranked
WHERE rn = 1            -- each advertiser's single biggest jump
ORDER BY jump DESC
LIMIT 10;
