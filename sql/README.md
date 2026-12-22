# SQL analysis

Eight questions about Google political ad spending, answered in SQL. The data runs from May 2018 to February 2026.

Run any query after loading the database (queries 5 and 6 also need `run_pipeline.py`):

```
sqlite3 -header -column db/political_ads.db < sql/01_top_california_spenders.sql
```

Spending figures are what Google reports, rounded to the nearest $100.

## 1. Who spends the most in California?

[`01_top_california_spenders.sql`](01_top_california_spenders.sql) · Top five of ten shown

| Rank | Advertiser | California spend | Share of their US spend |
|---|---|---|---|
| 1 | Safety for All Newsom Ballot Measure Committee | $13.8M | 99.9% |
| 2 | California Apartment Association | $12.7M | 99.9% |
| 3 | Yes on 27 | $10.4M | 96.1% |
| 4 | Harris Victory Fund | $10.2M | 16.0% |
| 5 | Mike Bloomberg 2020 | $8.6M | 13.9% |

**Takeaway:** the top three are state-focused groups, not candidates for president. Six of the top ten spent at least 90% of their US budget in California.

## 2. Is spending spread out or concentrated?

[`02_spend_concentration.sql`](02_spend_concentration.sql) · Top three of ten groups shown

| Group (10% of advertisers each) | Advertisers | Total spend | Share of total |
|---|---|---|---|
| Biggest spenders | 1,021 | $244.0M | 97.9% |
| Second | 1,020 | $3.8M | 1.5% |
| Third | 1,020 | $0.6M | 0.2% |

**Takeaway:** the top 10% account for nearly all the money. Two-thirds of advertisers show the smallest amount, $100.

## 3. How does spending build before an election?

[`03_election_countdown.sql`](03_election_countdown.sql)

| Election | US spend, last 26 full weeks | In last 8 weeks | In last 4 weeks | In final full week |
|---|---|---|---|---|
| 2020 | $430.4M | 67.7% | 45.1% | 13.8% |
| 2022 | $291.1M | 64.5% | 43.4% | 15.6% |
| 2024 | $698.6M | 67.5% | 45.3% | 15.4% |

**Takeaway:** the timing barely changes from one election to the next, even when total spending more than doubles.

## 4. Who made the biggest weekly jumps?

[`04_biggest_weekly_jumps.sql`](04_biggest_weekly_jumps.sql) · Top five of ten shown

| Advertiser | Week of | Week before | That week | Jump |
|---|---|---|---|---|
| Donald J. Trump for President | Aug 16, 2020 | $1.4M | $6.6M | $5.2M |
| Donald J. Trump for President 2024 | Nov 3, 2024 | $5.9M | $10.9M | $5.1M |
| Harris Victory Fund | Aug 18, 2024 | $2.1M | $6.5M | $4.4M |
| Biden for President | Oct 18, 2020 | $6.1M | $10.4M | $4.3M |
| Mike Bloomberg 2020 | Jan 19, 2020 | $2.7M | $6.3M | $3.6M |

**Takeaway:** nine of the ten biggest jumps came between August and Election Day. The exception is Bloomberg, whose jump came during the 2020 primaries.

## 5. How do the four advertiser types differ?

[`05_strategy_profiles.sql`](05_strategy_profiles.sql)

| Type | Advertisers | California ads | Median total spend | Video | Image | Text |
|---|---|---|---|---|---|---|
| Targeted video | 623 | 19,312 | $17,600 | 93% | 2% | 4% |
| Text-first | 459 | 5,650 | $2,200 | 3% | 1% | 96% |
| Broad video | 386 | 14,596 | $39,650 | 73% | 4% | 22% |
| Image-first | 239 | 7,227 | $2,600 | 8% | 84% | 8% |

**Takeaway:** the typical video-heavy advertiser spends 7 to 18 times as much as the typical text or image advertiser.

## 6. Who pays far more per impression than similar advertisers?

[`06_high_cost_advertisers.sql`](06_high_cost_advertisers.sql) · Top five of ten shown, for advertisers with 20 or more California ads

| Advertiser | Ads | Estimated cost per impression | Average for their type | Times average |
|---|---|---|---|---|
| Harris Victory Fund | 465 | $1.79 | $0.20 | 9.2x |
| Yes on 30 | 50 | $1.47 | $0.20 | 7.5x |
| Yes on 35 | 126 | $0.69 | $0.10 | 7.1x |
| Patel for Assembly 2024 | 35 | $0.44 | $0.06 | 7.0x |
| Schiff for Senate | 57 | $0.67 | $0.10 | 6.8x |

**Takeaway:** some advertisers pay several times more than similar ones. The data doesn't show why; narrow targeting and heavy competition for ad space are both possible.

## 7. Do advertisers come back for the next election?

[`07_returning_advertisers.sql`](07_returning_advertisers.sql)

| Election cycle | US advertisers | Returned next cycle | Share returning | Share of spend from those who returned |
|---|---|---|---|---|
| 2020 | 3,347 | 726 | 21.7% | 24.8% |
| 2022 | 4,323 | 857 | 19.8% | 35.3% |

**Takeaway:** only about 1 in 5 return. The true rate is probably higher, because a campaign that comes back under a new committee gets a new ID and counts as new.

## 8. Do the spending tables agree?

[`08_data_checks.sql`](08_data_checks.sql)

| Source | US total | Difference |
|---|---|---|
| Advertiser totals | $2,241.1M | (reference) |
| Weekly spending | $2,244.7M | +0.16% |
| Spending by state | $2,272.4M | +1.40% |

**Takeaway:** the totals are close enough to compare. Rounding many small amounts to the nearest $100 is a likely reason for the gap in the state table.
