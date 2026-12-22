-- Question: How does US spending build up before a November general election?
-- Tables:   weekly_spend, advertiser_stats
-- Skills:   JOIN on a date range, date arithmetic, conditional aggregation
-- Note:     Covers the last 26 full weeks (Sunday to Saturday) before Election Day.

WITH elections (cycle, election_day) AS (
    VALUES (2020, '2020-11-03'), (2022, '2022-11-08'), (2024, '2024-11-05')
),
weekly AS (
    SELECT
        e.cycle,
        -- 1 = last full week before Election Day
        CAST((julianday(e.election_day) - julianday(w.Week_Start_Date)) / 7 AS INTEGER) AS weeks_out,
        w.Spend_USD
    FROM weekly_spend AS w
    JOIN advertiser_stats AS a ON a.Advertiser_ID = w.Advertiser_ID
    JOIN elections AS e
      ON w.Week_Start_Date >= date(e.election_day, '-188 days')
     AND w.Week_Start_Date <= date(e.election_day, '-7 days')
    WHERE a.Regions = 'US'
)
SELECT
    cycle,
    SUM(Spend_USD) AS spend_last_26_weeks,
    ROUND(100.0 * SUM(CASE WHEN weeks_out <= 8 THEN Spend_USD END) / SUM(Spend_USD), 1) AS pct_in_last_8_weeks,
    ROUND(100.0 * SUM(CASE WHEN weeks_out <= 4 THEN Spend_USD END) / SUM(Spend_USD), 1) AS pct_in_last_4_weeks,
    ROUND(100.0 * SUM(CASE WHEN weeks_out = 1 THEN Spend_USD END) / SUM(Spend_USD), 1) AS pct_in_final_full_week
FROM weekly
GROUP BY cycle
ORDER BY cycle;
