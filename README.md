# COVID-19 Vaccination Analytics & Forecasting

## Overview

This project analyzes global COVID-19 vaccination data — how vaccination
activity grew over time, how it differed across countries, and what
statistical properties the data actually has — and then builds a small
forecasting pipeline to predict daily vaccination activity from its own
recent history. It uses the public `country_vaccinations.csv` dataset
(217 countries, December 2020 to June 2021). The project was built as a
2-month Data Science / Machine Learning internship project, entirely
inside Jupyter notebooks.

The forecasting target throughout is **global daily vaccinations** —
`daily_vaccinations` summed across all countries for each date.

## Project Objective

Understand the dataset properly before touching it, clean it with
documented and justified decisions (not blanket rules), explore and
quantify what's actually in it, engineer a small set of explainable
temporal features, and then test whether those features actually help
forecast daily vaccination activity better than simple baselines.

## Dataset

- **Source file:** `country_vaccinations.csv`
- **25,862 records**
- **217 countries**
- **15 original columns**
- **Date coverage:** 2020-12-02 to 2021-06-20 (201 unique dates)

Main variables: `total_vaccinations`, `people_vaccinated`,
`people_fully_vaccinated`, `daily_vaccinations_raw`,
`daily_vaccinations`, and their population-adjusted counterparts
(`*_per_hundred`, `daily_vaccinations_per_million`), plus `vaccines`,
`source_name`, and `source_website`.

The raw file lives in `data/raw/` and is never modified. All cleaning
and feature-engineering steps write to `data/processed/` instead.

## Project Workflow

```
Data Understanding
        ↓
Data Cleaning
        ↓
Exploratory Data Analysis
        ↓
Statistical Analysis
        ↓
Feature Engineering
        ↓
Time-Series Forecasting
        ↓
Model Evaluation
```

## Exploratory Analysis

- All the main vaccination variables (cumulative counts, daily counts,
  population-adjusted rates) are right-skewed — mean well above median
  in every case.
- Country reporting coverage is very uneven: observation counts per
  country range from 1 to 201 (mean 119.2).
- Raw totals and population-adjusted coverage tell different stories.
  China, the US, and India lead by raw `total_vaccinations`, but
  Gibraltar, the UAE, Malta, and Seychelles lead by
  `total_vaccinations_per_hundred` — almost none of the raw-total
  leaders show up in the coverage ranking.
- Global daily vaccination activity trended upward over the dataset's
  date range.
- A couple of extreme values (China's very high daily counts, a sharp
  spike in Bhutan) were checked in context rather than assumed to be
  errors — both had plausible explanations once examined.

## Statistical Analysis

- Descriptive statistics (mean, median, std, variance, quartiles, IQR)
  confirmed the right-skew seen visually, and skewness values (0.9–19.6
  across the main columns) backed that up numerically.
- IQR-based outlier checks showed raw/cumulative columns flagged far
  more often (14–15%) than population-adjusted columns (4–8%) —
  consistent with the box plots, nothing removed.
- Pearson and Spearman correlation were used together: `total_vaccinations`
  correlates very strongly with `people_vaccinated`/`people_fully_vaccinated`
  under both measures, while `daily_vaccinations` vs.
  `daily_vaccinations_per_million` is weak under Pearson (0.094) but
  moderate under Spearman (0.312) — population size breaks the linear
  relationship without breaking the monotonic one.
- ADF and KPSS tests were both run on the global daily series (not just
  one) since they test opposite null hypotheses — both agreed the
  series is non-stationary.
- ACF/PACF were used to look at autocorrelation structure ahead of
  feature engineering and ARIMA — the ACF decays slowly, typical of a
  trending series.

## Feature Engineering

Built from the global daily series, all leakage-checked:

- `lag_1`, `lag_7`, `lag_14` — recent/weekly/two-week history
- `rolling_mean_7`, `rolling_mean_14`, `rolling_std_7` — smoothed recent
  activity and its variability, shifted before rolling so the current
  day never leaks in
- `time_index` — a simple stand-in for the overall trend
- `day_of_week` — checked against the target and found weak once
  activity is summed globally, but kept anyway (cheap, explainable)

`diff_1` and `pct_change` were also created, but **excluded from the
predictor set** — both are calculated directly from today's target
value, so using them to predict today's target would leak the answer.
They're kept in the saved dataset as reference columns only.

## Forecasting Models

Five models were tested on the same 14-day held-out period (last 14
days of the 201-day series), using a chronological split — no
shuffling:

- **Naive** — predicts using yesterday's actual value
- **Seasonal Naive** — predicts using the value from 7 days ago
- **ARIMA(2,1,2)** — order chosen by AIC on training data only;
  evaluated with walk-forward one-step-ahead forecasting
- **Linear Regression** — trained on the engineered feature set
- **Random Forest** — trained on the same feature set

The same five models were then re-evaluated on 3 additional,
non-overlapping 14-day windows earlier in the series, to check whether
the ranking from the original window actually holds up (see
"Multi-Window Robustness Check" below).

## Model Results

Results for the original (most recent) 14-day test window:

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Linear Regression | 503,957 | 649,851 | 1.46% |
| Naive | 557,676 | 623,678 | 1.60% |
| ARIMA(2,1,2) | 560,375 | 718,127 | 1.62% |
| Random Forest | 929,559 | 1,053,047 | 2.70% |
| Seasonal Naive | 1,282,418 | 1,441,500 | 3.68% |

In this window, Linear Regression had the lowest MAE and MAPE, while
Naive had the lowest RMSE (traced to one large single-day miss in
Linear Regression's predictions, not a contradiction between the
metrics). Checking more than one window changes the overall picture —
see below.

## Multi-Window Robustness Check

Testing the original window alone risks drawing a conclusion from a
single, possibly unusual 14-day period. So the same 5 models were also
run on 3 earlier, non-overlapping 14-day windows (chosen by a fixed
rule before looking at any results), for 4 windows total. Win counts
across all 4 windows:

| Model | MAE wins | RMSE wins | MAPE wins |
|---|---:|---:|---:|
| ARIMA | 3/4 | 2/4 | 3/4 |
| Linear Regression | 1/4 | 1/4 | 1/4 |
| Naive | 0/4 | 1/4 | 0/4 |
| Random Forest | 0/4 | 0/4 | 0/4 |
| Seasonal Naive | 0/4 | 0/4 | 0/4 |

**ARIMA was the strongest overall forecasting approach across the
multiple chronological evaluation windows.** **Linear Regression was
the strongest feature-based ML model and consistently outperformed the
Naive baseline on MAE** in all four windows tested, which is a real
sign the engineered features help — it just wasn't the single best
model once more than one time period was checked. Random Forest and
Seasonal Naive were consistently the weakest models, and got
noticeably worse in the earlier windows (where the series was rising
more steeply).

## Multicollinearity Check

The Linear Regression predictor set includes several lag and rolling
features built from the same underlying series (`lag_1`, `lag_7`,
`lag_14`, `rolling_mean_7`, `rolling_mean_14`), so they're highly
correlated with each other. Checking with Variance Inflation Factor
(VIF) confirmed this is severe for those five features (VIF in the
hundreds to thousands), while `time_index`, `rolling_std_7`, and
`day_of_week` are largely unaffected. This doesn't hurt the model's
predictions, but it means Linear Regression's individual coefficients
can't be read as independent effects — for example, `rolling_mean_7`
has a negative coefficient despite correlating almost perfectly with
the target, which is a multicollinearity artifact, not a real negative
relationship. No features were removed, since the redundancy doesn't
cost prediction accuracy.

## Key Findings

- Vaccination variables (cumulative, daily, and population-adjusted)
  were all strongly right-skewed.
- Country reporting coverage varied considerably — from 1 to 201
  observations per country.
- Population-adjusted rankings differed almost entirely from raw
  vaccination-total rankings.
- Global daily vaccination activity showed a strong upward trend and
  was confirmed non-stationary by both ADF and KPSS.
- Lagged variables (especially `lag_1`) captured very strong temporal
  dependence, consistent with the high autocorrelation found earlier.
- Random Forest did not outperform the simpler approaches — its
  predictions stayed in an unusually narrow range, a known limitation
  of tree-based models trying to extrapolate a continuing trend with
  limited training data.
- In the original test window, Linear Regression gave the lowest MAE,
  but Naive gave the lowest RMSE — a genuine, investigated finding, not
  a contradiction (traced to one larger single-day error in Linear
  Regression's predictions).
- Checking 3 additional 14-day windows showed ARIMA was actually the
  strongest, most consistent model overall, not Linear Regression —
  the original single-window result didn't tell the whole story.
- Linear Regression's individual coefficients can't be trusted due to
  severe multicollinearity between the lag/rolling features (VIF in
  the hundreds to thousands) — the model still predicts well, but
  "which feature matters most" can't be read off the coefficients.

## Limitations

- Only 201 daily observations total, with a 14-day test window — small
  for any of these methods.
- Covers only the early vaccination rollout period (through
  2021-06-20); results shouldn't be assumed to generalize to later
  phases of the rollout.
- Global aggregation across 217 unevenly-reporting countries hides
  country-level behavior.
- No external variables (policy changes, vaccine supply, new variants)
  are included.
- ARIMA was evaluated with walk-forward refitting while the ML models
  were trained once — not identical retraining procedures.
- Only 4 test windows were checked in the robustness analysis — still
  a small sample of possible periods, and the ranking could look
  different again on other windows.

## Project Structure

```
covid-vaccination-analytics/
├── data/
│   ├── raw/                 # Original, unmodified dataset
│   └── processed/           # Cleaned dataset + engineered features
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_statistical_analysis.ipynb
│   ├── 05_feature_engineering.ipynb
│   └── 06_forecasting.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

This is a **notebook-centric** project — all data loading, cleaning,
analysis, feature engineering, modeling, and evaluation lives inside the
notebooks in `notebooks/`. No standalone Python modules (`src/`) are
used.

## How to Run

1. Clone the repository.
2. Create and activate a virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Launch Jupyter (or open the project in VS Code with the Jupyter
   extension).
5. Run the notebooks in order, from the project root, so relative paths
   resolve correctly:

   ```
   notebooks/01_data_understanding.ipynb
   notebooks/02_data_cleaning.ipynb
   notebooks/03_eda.ipynb
   notebooks/04_statistical_analysis.ipynb
   notebooks/05_feature_engineering.ipynb
   notebooks/06_forecasting.ipynb
   ```

## Notebooks

- **`01_data_understanding.ipynb`** → dataset structure, data types, and
  missing-value checks
- **`02_data_cleaning.ipynb`** → validation, duplicate checks, and
  documented missing-value treatment decisions
- **`03_eda.ipynb`** → distributions, country comparisons, and time
  trends
- **`04_statistical_analysis.ipynb`** → descriptive statistics,
  skewness, outliers, correlation, and stationarity tests
- **`05_feature_engineering.ipynb`** → lag/rolling/trend features with
  explicit leakage checks
- **`06_forecasting.ipynb`** → baseline, statistical, and ML
  forecasting models, comparison, and detailed evaluation
