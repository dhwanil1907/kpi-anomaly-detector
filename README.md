# KPI Anomaly Detector

Flags unusual days in a daily metric by combining the votes of five detection methods, and shows
them in a Streamlit dashboard. Tested on Apple (AAPL) stock data from 2019 to 2026.

**In simple terms:** businesses watch daily numbers such as sales or visits, and want to know
when a day looks wrong. This project does that automatically. Five different methods each look at
the data and say whether a day seems unusual. If at least two agree, the day is flagged. I tried
it on Apple's stock price, because big market events are public, so I could check whether the
flagged days matched real news. You can also upload your own spreadsheet to the dashboard.

![Dashboard on the sample AAPL data](docs/dashboard.png)

## Why it exists

I built this on my own out of curiosity: could a program spot unusual days in a metric without
being told what unusual looks like? I also wanted to compare simple statistical rules with
machine learning models and see whether the models were worth the extra work.

## Results

**Short answer: the combined detectors barely beat a one-line rule.** I ranked days by how many
detectors flagged them and compared the top of the list with 15 market events I picked by hand.
The baseline ranks days only by the size of the daily price move.

| Share of top days that match a known event | Top 5 | Top 10 | Top 20 |
| --- | --- | --- | --- |
| Baseline: size of the daily move | 60% | 40% | 35% |
| Five detectors combined | 60% | 50% | 35% |

- **The gain is one extra match in the top 10,** which is too small to call a real improvement.
- **All five matches in the top 10 come from the COVID crash,** between February 27 and March 16,
  2020.
- **The top 10 catches 5 of the 15 events** (33.3%).
- **50 of 1,956 days (2.56%)** were flagged by at least two detectors.
- **Random seeds don't change the picture:** the top-5 and top-10 results were the same across
  five seeds.

These numbers come from the saved run in [`notebook/kpi.ipynb`](notebook/kpi.ipynb), on data
through November 20, 2026.

## Quickstart

**Prerequisites:** Python 3.13 or 3.14. Sample data is included, so the dashboard needs no
download.

```bash
git clone https://github.com/dhwanil1907/kpi-anomaly-detector
cd kpi-anomaly-detector
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. With the default settings it shows:

```
Days analysed: 1,928    Anomalies found: 42    Active detectors: 4
```

This differs from the results above because One-Class SVM is off by default and the first 28 rows
of the sample are used to build features.

**Run the notebook.** Jupyter isn't in `requirements.txt`, so install it first. The notebook
downloads prices from Yahoo Finance, so its numbers can differ slightly from the saved ones.

```bash
pip install jupyter
cd notebook
jupyter notebook kpi.ipynb
```

## Data

- **Source:** daily AAPL prices and volume from Yahoo Finance, through `yfinance`: 1,984 trading
  days from January 2, 2019 to November 20, 2026. A fixed copy, starting February 12, 2019, is
  in `data/raw/aapl_snapshot.csv`.
- **Features given to the models (6):** log return, log volume, 1-day and 7-day percent change,
  day of week and month.
- **Events used for checking:** 15 dates in `KNOWN_EVENTS` (`src/evaluate.py`), such as the COVID
  crash, the 2022 rate hikes and the August 2024 sell-off. A flag counts as a match if it falls
  within one day of an event.

## How it works

1. **Build features** from the raw prices (`src/features.py`).
2. **Run five detectors** (`src/detect.py`):

   | Detector | Type | Flags a day when |
   | --- | --- | --- |
   | Z-score | Statistical | its daily change is more than 3 standard deviations from average |
   | IQR | Statistical | its daily change is far outside the middle half of all days |
   | Isolation Forest | Machine learning | it is easy to separate from the other days |
   | One-Class SVM | Machine learning | it falls outside the boundary of normal days |
   | Local Outlier Factor | Machine learning | it sits apart from its most similar days |

3. **Count the votes.** A day is flagged when at least two detectors agree. You can change this in
   the dashboard.
4. **Check the top days** against the known events (`src/evaluate.py`).
5. **Explain the flags** with SHAP, which shows how much each feature pushed the Isolation Forest
   towards calling a day unusual (`src/explain.py`). For the five most unusual days, the size of
   the price change was the main reason.

**Key design decision: use price changes, not prices.** Apple's price rises over the years, so a
model that sees the price itself would call recent days unusual just because the price is higher.
A stationarity test (ADF) backs this up: the raw price drifts over time (p about 0.94), while
daily returns don't (p near 0). The models therefore only see changes, volume and calendar
features.

## Limitations

- **The event list is small and hand-picked.** It has 15 dates, 8 of them from the COVID crash,
  and none after 2024. Real moves outside the list count as misses.
- **Results change with the data download.** Yahoo adjusts old prices. A fresh download of the
  same dates gave 40% for the top 5 and 30% for the top 10.
- **The Isolation Forest isn't stable over time.** Versions trained on the first and second half
  of the data shared only 21% of their flagged days.
- **The number of flags is partly my choice.** The machine learning detectors are told to expect
  about 2% unusual days.
- **The daily move is counted twice.** Log return and 1-day percent change are almost the same
  number.
- **It has only been tested on one stock,** not on a real business metric.
- **There are no automated tests.**

## What I'd do next

- Test it on a real business metric, such as daily sales, with known incidents.
- Remove the duplicate and calendar features and see if the results improve.

## Project structure

| Path | What it does |
| --- | --- |
| `app.py` | Streamlit dashboard: settings, charts and CSV download |
| `src/io.py` | Loads prices from Yahoo Finance or a CSV |
| `src/features.py` | Builds the features |
| `src/detect.py` | The five detectors and the vote |
| `src/evaluate.py` | Known events and match rates |
| `src/explain.py` | SHAP explanations |
| `src/viz.py` | Charts |
| `configs/default.yaml` | Dates and model settings for the notebook |
| `notebook/kpi.ipynb` | The full analysis with saved results |
