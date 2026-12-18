# US stock forecaster

A small web app that runs on your own computer. Pick a US share (30 large companies are built in, and you can type any other US ticker) and it shows:

- **Current trend** (strong uptrend to strong downtrend) and **risk level** (low, medium or high)
- **Chance of a rise** over the next week (5 trading days) and month (20 trading days)
- **Expected return range**: where the return is expected to land 8 times out of 10, not a single price target
- **Key factors** pushing today's forecast up or down
- **Walk-forward back-test**: how the model would have done on years of data it had never seen
- **Charts** and **Excel/CSV downloads**

It also covers the 7 major US dollar currency pairs (EUR/USD, GBP/USD, USD/JPY, AUD/USD, USD/CAD, USD/CHF, NZD/USD), with news sentiment and an overall bullish/bearish lean for each.

It uses free data only and costs nothing to run.

> **Important.** These are statistical estimates from historical data, not predictions or financial advice. Short-term share price moves are very hard to forecast. The app is built to show you honestly how much (or how little) skill the model has for each share, and it moderates its probabilities to match.

## What it uses

| Data | Source | Key needed? |
| --- | --- | --- |
| Daily prices and volume (split and dividend adjusted) | Yahoo Finance | No |
| S&P 500, VIX, 10-year and 3-month Treasury yields, US dollar index, oil, gold, high-yield bonds, sector ETFs | Yahoo Finance | No |
| Interest rates, inflation, GDP, unemployment, yield curve, credit spreads | FRED (St. Louis Fed) | No (optional free key) |
| Revenue, profit, EPS, balance sheet | SEC EDGAR | No key, but you must give a name and email |
| Technical indicators (moving averages, RSI, MACD, Bollinger bands, ATR, volatility, volume) | Calculated from prices | – |

| News tone for each currency and its central bank (forex pairs) | GDELT | No |

## Setup (once)

You need Python 3.10 or newer. On Windows, install it from [python.org](https://www.python.org/downloads/) and tick "Add Python to PATH".

```bash
git clone https://github.com/BozGitHub/US-stocks.git
cd US-stocks

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Mac / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Then copy `.env.example` to `.env` and put your name and email in `SEC_USER_AGENT`:

```
SEC_USER_AGENT="Jane Smith jane@example.com"
```

The SEC asks every automated user to identify themselves this way; there is no sign-up. Without it the app still works, using prices and economic data only.

A FRED API key is optional. Without one the app uses FRED's public CSV downloads. If you want one, it is free at <https://fred.stlouisfed.org/docs/api/api_key.html>.

## Run the app

```bash
streamlit run app.py
```

Then open <http://localhost:8501> in your browser. Choose a share and press **Analyse**. The first run for a share takes about a minute (downloading data and running the back-test); after that results are cached.

To view it on your phone while your computer is on the same Wi-Fi, use the "Network URL" Streamlit prints in the terminal.

## Run every share at once

```bash
python scripts/run_universe.py              # all 30 shares and 7 FX pairs, about 15–30 minutes
python scripts/run_universe.py AAPL MSFT    # only these
```

This writes `results/summary.csv` and `results/results.json`, which the app's **Today's results** page shows. Online, a daily GitHub job does this for you (see below).

## Put it online (free)

Everything runs on one website: Streamlit Community Cloud hosts the app, and a GitHub job refreshes the results every weekday.

**1. Daily results (GitHub Actions).** Already set up in `.github/workflows/daily-forecasts.yml`. It runs at 22:30 UTC, Monday to Friday, after the US market closes, and commits the new `results/` to the repo. To give it company accounts too, add a repository secret:

- GitHub repo → **Settings** → **Secrets and variables** → **Actions** → **New repository secret**
- Name `SEC_USER_AGENT`, value your name and email, e.g. `Jane Smith jane@example.com`
- Optional: `FRED_API_KEY`

To run it straight away: **Actions** tab → **Daily forecasts** → **Run workflow**. A run takes about 20–40 minutes and fits easily within GitHub's free 2,000 minutes a month for private repos.

**2. The website (Streamlit Community Cloud).**

1. Go to <https://share.streamlit.io> and sign in with GitHub. Allow it to see private repos when asked.
2. **Create app** → **Deploy a public app from GitHub** (the app itself stays private to you because the repo is private): repository `BozGitHub/US-stocks`, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose Python 3.12 and paste into **Secrets**:
   ```toml
   SEC_USER_AGENT = "Jane Smith jane@example.com"
   ```
4. Press **Deploy**. You get a `….streamlit.app` link that works on your phone. Each time the daily job commits new results, the site updates itself.

The site opens on **Today's results**; tap **Full analysis** (or use **Analyse a share** in the side menu) for charts, factors, back-test and downloads of any US share. On the free servers a fresh full analysis takes one to three minutes.

## Run the tests

```bash
pytest
```

The tests use synthetic data, so they run offline. They check that no feature uses information from the future, that economic data is only used after it was published, and that company accounts are dated by when they were filed.

## How the forecast works

1. **Features.** For every trading day, about 60 inputs are calculated from the share's price and volume, the wider market, the economy and (where available) the company's accounts. Every input uses only what was known at that day's close:
   - economic figures are dated by when they were published (for example, CPI about 45 days after the month it covers);
   - company accounts are dated by the day they were filed with the SEC, and later restatements are ignored.
2. **Models.** For each horizon, XGBoost fits two models: a classifier for the chance of a rise and a quantile model for the 10th, 50th and 90th percentile of the return. Both are kept deliberately simple (shallow trees, strong regularisation) because stock returns are noisy and complex models overfit.
3. **Walk-forward back-test.** Starting three years in, the model is refitted every quarter using only data whose outcome was already known, then scored on the following quarter it had never seen. This repeats up to today.
4. **Skill adjustment.** The back-test measures how much of the model's view is worth trusting. The probability you see is `usual rate + w × (model − usual rate)`, where `w` (0 to 1) is fitted on past back-test predictions. If the model showed no reliable skill for a share, `w` is near 0 and the forecast stays close to how often that share has risen historically. The raw model probability is shown alongside.
5. **Trend and risk** are simple, transparent rules (moving averages, recent returns, volatility, drawdown, beta), separate from the model.

### Forex pairs, news and the overall lean

Forex pairs go through the same model and back-test as shares (company accounts don't apply). "Up" means the first currency strengthens: for EUR/USD, the euro rising against the dollar.

**News sentiment.** GDELT scores how positive or negative the wording of world news is. For each currency the app tracks the daily average tone of English-language news about it and its central bank (for example "European Central Bank" or "Federal Reserve"). It compares the last week with the weeks before: if EUR news has turned more positive than usual while USD news hasn't, EUR/USD leans bullish. A score above +0.5 is bullish and below −0.5 bearish. GDELT only searches the last three months, so this can't be back-tested yet; the daily job saves each day's scores to `results/news_history.csv` so it can be tested once enough history builds up.

**Overall lean.** The model (chance of a rise vs the usual rate), the trend and, for forex, the news each vote bullish, bearish or neutral, and the lean sums the votes. It is a summary of those readings, not a separate forecast.

### Reading the back-test

- **ROC AUC**: 0.50 means no better than a coin flip at telling rises from falls; 0.55 or more is meaningful for daily stock data.
- **Range coverage**: how often the actual return landed inside the 80% range. Close to 80% means the ranges are honest.
- **Calibration chart**: when the model said 60%, did the share rise about 60% of the time?
- **Illustrative strategy**: hold the share when the chance of a rise is at least 55%, otherwise cash, compared with simply holding it. This ignores taxes and most costs.

What to expect: for most large US shares, the back-test shows little or no reliable short-term skill. That is normal for liquid shares and is the honest result; the range forecasts and risk measures are usually more useful than the direction probability.

## Project layout

```
app.py                     Streamlit app
forecaster/config.py       Share list, data series, model settings
forecaster/data_sources.py Yahoo Finance, FRED and SEC EDGAR downloads (cached in data/cache)
forecaster/fundamentals.py Point-in-time company accounts from SEC XBRL data
forecaster/features.py     Technical, market, macro and fundamental features
forecaster/model.py        XGBoost models, walk-forward back-test, skill adjustment
forecaster/analysis.py     Trend and risk rules
forecaster/pipeline.py     Runs everything for one ticker
forecaster/news.py         GDELT news tone and the overall lean
forecaster/reports.py      Excel and CSV exports
scripts/run_universe.py    Batch run over all shares
results/                   Latest batch results (updated by the daily job)
.github/workflows/         Daily GitHub job
tests/                     Offline tests
```

## Changing things

- **Shares**: edit `UNIVERSE` in `forecaster/config.py` (ticker, name, sector ETF).
- **Currency pairs**: edit `FX_PAIRS`, and `CURRENCY_NEWS_QUERIES` for a new currency's news search.
- **Horizons**: edit `HORIZONS` (in trading days).
- **Model settings**: `XGB_CLASSIFIER_PARAMS`, `XGB_QUANTILE_PARAMS`, `RETRAIN_EVERY`, `SIGNAL_THRESHOLD`.

## Ideas for later

- Pool all shares into one model (more data per fit) and rank shares against each other
- News sentiment for shares
- UK shares (Companies House data, LSE prices)
