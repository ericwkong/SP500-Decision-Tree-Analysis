# Predicting S&P 500 direction with supervised learning
INST414 Module 5 | Educational analysis, not a trading strategy

## Question
Can historical momentum and volatility predict the next month's S&P 500 price direction better than a majority-class baseline?

## Sources and data collection
- Month-end S&P 500 closing levels: [Amsflow historical returns table](https://amsflow.com/data-reports/historical-returns/SPX), January 2010–December 2025. Selected values also checked against [FRED SP500](https://fred.stlouisfed.org/data/SP500) (2018-12, 2019-12, 2020-12, 2021-12, 2024-12, 2025-12).
- Month-end VIX close: [DataHub finance-vix monthly CSV](https://raw.githubusercontent.com/datasets/finance-vix/main/data/vix-monthly.csv), derived from the Cboe series. See [Cboe VIX description](https://www.cboe.com/tradable-products/volatility-trading).
- Direct network requests were blocked in the execution environment. The 192 pairs were transcribed from browser-readable public tables, then parsed in Python. No synthetic data. Source data is for local educational use; do not upload source snapshots or raw/processed market records to a public repository without checking permissions.

## Reproduce
Python 3.11+ recommended. `python -m pip install -r requirements.txt`, then `python analysis.py`. The local `data/source_monthly.txt` stores the exact input in one row per year, with 12 month-end closing levels for each series in January–December order, separated by a semicolon. If not included in the public repo, reconstruct it using the linked tables in this format (the first line can be a comment):

```
YEAR: twelve SP500 closing levels; twelve VIX closing levels
```

`collect_data.py` provides an optional automatic route to reconstruct that snapshot from the publicly accessible monthly table and VIX CSV; it was not network-tested in the offline execution environment. Check data provenance, permissions and values before using it. The analysis script is tested on the supplied local snapshot.

## Methods
185 labeled rows from 192 monthly observations; 149 training outcomes ending December 2022; 36 test outcomes January 2023–December 2025. Six predictors known at month-end, target next month's price direction. Four forward-validation splits with a one-row gap, depths 1–4, min leaf size 10. Majority-class dummy benchmark. Test set not used for tuning. Five largest absolute-return errors selected (including both error types if present).

## Results
Decision tree and baseline both 25/36 correct (69.44%); balanced accuracy 50%; 11 false positives, zero true negatives. Tree depth 1; only six-month return used; both leaves predict up. No evidence of improved directional prediction in this sample. See results and figures locally.

## Publishing
Create a GitHub repository and upload `analysis.py`, `collect_data.py`, `requirements.txt`, `README.md`, and `.gitignore`. Do not upload `data/` or per-observation predictions unless redistribution permissions are confirmed. You can include aggregate result figures where permitted. Replace the placeholder link in the article with your actual repository URL.
