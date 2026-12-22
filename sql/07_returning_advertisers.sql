-- Question: How many advertisers from one election cycle come back for the next?
-- Tables:   weekly_spend, advertiser_stats
-- Skills:   cohort retention with a self LEFT JOIN
-- Note:     A cycle is January 1 of the election year through Election Day.
--           A campaign that comes back under a new committee has a new ID, so it
--           counts as new. True return rates are probably higher.

WITH elections (cycle, start_day, election_day) AS (
    VALUES (2020, '2020-01-01', '2020-11-03'),
           (2022, '2022-01-01', '2022-11-08'),
           (2024, '2024-01-01', '2024-11-05')
),
active AS (
    SELECT e.cycle, w.Advertiser_ID, SUM(w.Spend_USD) AS spend
    FROM weekly_spend AS w
    JOIN advertiser_stats AS a ON a.Advertiser_ID = w.Advertiser_ID
    JOIN elections AS e ON w.Week_Start_Date BETWEEN e.start_day AND e.election_day
    WHERE a.Regions = 'US'
    GROUP BY e.cycle, w.Advertiser_ID
    HAVING SUM(w.Spend_USD) > 0
)
SELECT
    cur.cycle,
    COUNT(*)                    AS advertisers,
    COUNT(nxt.Advertiser_ID)    AS returned_next_cycle,
    ROUND(100.0 * COUNT(nxt.Advertiser_ID) / COUNT(*), 1) AS pct_returned,
    ROUND(100.0 * SUM(CASE WHEN nxt.Advertiser_ID IS NOT NULL THEN cur.spend ELSE 0 END)
          / SUM(cur.spend), 1)  AS pct_of_spend_from_returners
FROM active AS cur
LEFT JOIN active AS nxt
       ON nxt.Advertiser_ID = cur.Advertiser_ID
      AND nxt.cycle = cur.cycle + 2
WHERE cur.cycle < 2024          -- 2026 is not finished, so 2024 has no next cycle yet
GROUP BY cur.cycle
ORDER BY cur.cycle;
