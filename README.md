# How California political advertisers spend on Google

Political ad data is public but hard to read. This project turns Google's raw files into four clear advertiser types, and an interactive dashboard for exploring them.

**[Open the live Tableau dashboard](https://public.tableau.com/app/profile/karn.patel/viz/PoliticalAdsDashboard/Dashboard2?publish=yes)** · [SQL analysis and results](sql/README.md)

## What we found

We grouped 1,781 advertisers who ran 52,071 ads aimed at California. After setting aside 74 with unusual behavior, four types stood out:

| Advertiser type | Advertisers | Main ad format | Median total spend |
|---|---|---|---|
| **Targeted video:** aims by age and gender | 623 | Video (93%) | $17,600 |
| **Text-first:** little age or gender targeting | 459 | Text (96%) | $2,200 |
| **Broad video:** little age targeting | 386 | Video (73%) | $39,650 |
| **Image-first** | 239 | Image (84%) | $2,600 |

Ad format and targeting separate these groups more than budget does.

![Table chart of ad format and targeting for the four advertiser types](images/strategy_profiles.svg)

SQL analysis of the same data adds the bigger picture:

- **A few advertisers dominate.** The top 10% account for 98% of political ad spending shown in California.
- **Spending comes late.** In 2020, 2022 and 2024, about two-thirds of the last six months' US spending came in the final eight full weeks before Election Day.
- **Most advertisers don't return.** Only about 1 in 5 from one election cycle advertised again in the next under the same account.

## How it works

1. **Load:** raw Google CSV files go into a SQLite database.
2. **Build features:** four source tables become 20 features per advertiser, covering spending, timing, ad format, targeting and location.
3. **Set aside outliers:** DBSCAN flags unusual advertisers and gives a reason for each.
4. **Group:** K-Means forms the four types, and hierarchical clustering checks them. The two methods agree on 71% of advertisers.
5. **Label:** random forests find what makes each group different and name it.
6. **Explore:** results go to a Tableau dashboard, where users can switch between methods.

## Run it yourself

You need Python 3 and these packages:

```
pip install pandas numpy scikit-learn scipy matplotlib
```

1. **Get the data.** Download our [exact snapshot](https://drive.google.com/drive/folders/1dEoctfTQRWxuXUxLEBpqajpCfpOXzpza?usp=sharing), or a newer copy from the [Google Ads Transparency Center](https://adstransparency.google.com/political?region=US&topic=political) (results will differ slightly). Put the CSV files in `data/raw/` without renaming them.
2. **Load the database:** `python load_political_ads.py`
3. **Run the pipeline:** `python run_pipeline.py`

Results are saved in `output/`. The dashboard uses `output/data/tableau_dashboard.csv`, and `tableau/` has a copy you can open in Tableau.

## What's in this repo

| Path | Contents |
|---|---|
| `load_political_ads.py` | Loads the raw CSV files into SQLite |
| `inspect_political_ads.py` | Prints a summary of each table |
| `run_pipeline.py`, `src/` | Feature building, outlier detection, clustering and validation |
| `sql/` | Eight analysis queries with results |
| `tableau/` | Dashboard file and public link |

## Limitations

- **The groups overlap.** The silhouette score is 0.19, so treat the types as common patterns rather than strict categories.
- **Costs are estimates.** Google reports each ad's spend and impressions as ranges, so we use the middle of each range.
- **Total spend covers all states,** not only California.
- **This covers Google only,** not Meta, TV or other platforms.

## Team

Course project for CSE 6242, Data and Visual Analytics, Georgia Tech, Spring 2026.

- **Roger Wang:** overall pipeline and project structure; data loading, cleaning and feature building
- **Rohit Kuppireddy:** data loading, cleaning and feature building
- **Ankit Mittal:** outlier detection, clustering and cluster labels
- **Karn Patel and Vaishnavi Sai Mullapudi:** Tableau dashboard

The SQL analysis was added in December 2026, after the course ended.
