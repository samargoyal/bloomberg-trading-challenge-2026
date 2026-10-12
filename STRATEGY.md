# The Jump Engine

Strategy and backtest for the 2026 Bloomberg Global Trading Challenge (trading 12 Oct – 13 Nov 2026).

---

## Summary

- **The idea:** every afternoon, buy up to 5 stocks that are **locked at their daily price limit** in Asian markets, and sell them at the **next morning's open**. Stocks stuck at limit-up have more buyers than the limit allows, and that demand spills into the next opening price.
- **The picker:** a machine-learning model, trained on 437,798 past jumps, scores every stock that rose 5% or more today and predicts its gain by tomorrow's open. We buy only stocks above a cutoff.
- **The backtest:** walk-forward from 2013 to October 2026 (each year's model trained only on earlier years), with 0.3% cost per buy and per sell:

| | Result |
|---|---|
| Trade win rate | **67%** (73% in 2023–2026) |
| Average trade after costs | **+2.0%** overnight |
| Typical five-week result vs the index | **+36%** (+57% in 2023–2026) |
| Five-week windows that beat the index | **95%** (100% in 2023–2026) |
| Maximum drawdown | **−17.2%** (2018) |
| Contest 2023 / 2024 / 2025 | **+40% / +315% / +61%** vs index: about **2nd / 1st / 4th** |
| Statistical significance | p < 10⁻⁶⁵ on data never used to build it; beats random picks from the same stocks (p = 0.001) |

- **Why it works only in the challenge:** in a real market, a buy order on a stock locked at limit-up usually doesn't fill. Bloomberg confirmed that TMSG fills at **"the next tick after submission"**, so the simulator fills it. Confirm this with a **$10,000 test trade** before going full size.

---

## How to read the numbers

The contest ranks teams on **Relative P&L**: how much more you made than the WLS index with the same money.

> **"+40% vs index"** = we beat the index by 40 percentage points = about **+$400,000** relative on $1,000,000.

---

## 1. Why this strategy

We first tested conventional ideas: momentum, value, low volatility, seasonality, earnings drift, and a model hunting for stocks likely to rise 50%+. The best had about a **2–3% chance** of reaching +60% in five weeks. Past winners scored:

| Year | Winner | 3rd place |
|---|---|---|
| 2023 | +64% | +32% |
| 2024 | +168% | +101% |
| 2025 | +410% | +119% |

Scanning every WLS stock in the 2025 contest window showed that **no buy-and-hold portfolio could reach +410%**. The best 5 stocks held all five weeks made +178%. Winners must have rotated fast between stocks that were jumping. Many of the biggest movers were Asian stocks rising by exactly their daily price limit, which led to this strategy.

---

## 2. How we pick stocks

### Step 1: Today's jumpers (candidates)
A WLS stock **outside the US** is a candidate if:
- **Up 5% or more today** (in USD): the edge comes from stocks that jumped.
- **Price at least $1:** penny stocks have tick noise and bad data.
- **At least $1 million traded per day:** the price data is reliable, the stock keeps printing ticks so our order fills, and growing positions can be absorbed.

US stocks are excluded because the model **loses money** on them (tested; see section 6).

### Step 2: 28 measurements per stock

| Group | Measurements |
|---|---|
| Price limit | At its daily limit? Days in a row? Locked **all day**, or hit the limit and slipped back? Limit size (China 10/20%, Taiwan 10%, Korea 30%, Japan by price band, India circuit bands, Saudi 10%) |
| Today's trading | Today's gain, opening gap, high-to-low range, closing position in the day's range |
| Recent history | Returns over 1, 2, 5, 21, 63 days; 20- and 63-day volatility; position in the 52-week range |
| Activity | Volume vs its normal level, daily traded value, share price |
| Market mood | Home market's move today, share of that market jumping, share of China at limit-up, global index yesterday, day of week |

### Step 3: Predict the gain to tomorrow's open
- **The model:** gradient boosting (scikit-learn `HistGradientBoostingRegressor`: 600 trees, learning rate 0.03, minimum leaf 200).
- **What it predicts:** the actual trade return, from buying near today's close to selling at tomorrow's open.
- **Training:** on all past candidates. For the backtest, each year's model saw only earlier years.

### Step 4: The cutoff
- **The rule:** buy only if the predicted gain is at least the **threshold**.
- **The threshold:** the median score of the 5th-best pick over the previous 250 trading days. It's **2.62%** as of 9 October 2026.
- **Why a fixed cutoff:** markets close at different times, so stocks can't be compared across markets on the same afternoon. A stock is bought when its market closes if it clears the cutoff.

### Step 5: Buy as each market closes
- **Order:** Taiwan → Korea, Japan → China → Hong Kong → India → Saudi Arabia → Europe.
- **Slots:** at most **5 stocks per day**, **20% of current portfolio value each**. Bloomberg confirmed the 20% cap grows with the portfolio, so profits compound. Once 5 are bought, later markets are skipped.

### Step 6: Sell at the next open
- **The sell order:** enter it after the stock's market has closed.
- **The fill:** TMSG fills an order placed while the market is closed at the **next opening price**.

### Real example: Friday 9 October 2026, China
- **Candidates:** 12 WLS A-shares closed locked at their limit.
- **Picked:** **Mango Excellent Media (300413 C2)** scored +2.97%, above the 2.62% cutoff, so **buy $200,000**.
- **Skipped:** the others scored 1.2–2.6%. Stocks up 5–11% without a lock scored about 0%: they usually give back their gains by the next open.

---

## 3. Backtest setup

| Item | Setting |
|---|---|
| Universe | ~9,800 WLS stocks with Yahoo Finance prices (US, Europe, Japan, Korea, Taiwan, China, Hong Kong, India, Saudi Arabia and others), all in USD |
| Period | Jan 2013 – Oct 2026 (3,461 trading days) |
| Model training | Walk-forward: the model for year Y is trained only on data before 1 January Y |
| Development / holdout | All design choices made on **2013–2022**; **2023–2026** used only to report results |
| Entry | Limit-locked stocks bought at the close of the signal day. Unlocked stocks bought **one day later** (conservative) |
| Exit | Next opening price |
| Costs | 0.3% per buy and per sell (0.6% per round trip) |
| Cash | Unused slots track the global index (VT) |
| Benchmark | VT, the closest public match to the WLS index (global large, mid and small caps) |
| Look-ahead check | Features from markets that close later (for example China's breadth used for Taiwan) use the previous day's value. A leak found during development was fixed, and all results here are from after the fix |

---

## 4. Results

These are for the **followable rule** described in section 2.

### Trades (buy at close → sell at next open)

| | 2013–2026 | 2023–2026 holdout |
|---|---|---|
| Trades | 11,849 (~980 a year) | 3,574 |
| **Win rate** | **67.2%** | **72.7%** |
| Average trade, after costs | **+2.00%** | **+2.62%** |
| Median trade | +1.21% | +1.84% |
| Average win / average loss | +3.88% / −1.84% | +4.38% / −2.07% |
| Win/loss size ratio | 2.1 | 2.1 |
| **Profit factor** (total gains ÷ total losses) | **4.3** | **5.6** |
| Best / worst trade | +49% / −34% | +30% / −22% |
| Picks that were limit-locked | 90% | 98% |

### Daily portfolio

| | 2013–2026 | 2023–2026 holdout |
|---|---|---|
| Average day | +1.41% | +2.03% |
| Average day vs index | **+1.38%** | **+1.96%** |
| Days with a gain | **74.5%** | **80.7%** |
| Days beating the index | 67% | 76% |
| Best / worst day | +13.5% / −9.1% | +11.5% / −8.8% |
| Annualised volatility | 36% | 40% |
| Sharpe ratio | 10.0 | 12.7 |
| Sortino ratio | 21.9 | 26.2 |
| **Maximum drawdown** | **−17.2%** (Oct–Nov 2018, recovered in 39 trading days) | **−14.8%** (April 2025 tariff shock, recovered in 14 days) |
| Maximum drawdown vs index | −14.7% | −12.9% |
| Longest losing streak | 8 days | 5 days |
| Days with at least one position | 88% | 93% |

### Five-week windows (contest length), vs index

| | 2013–2026 | 2023–2026 holdout |
|---|---|---|
| **Median** | **+36%** | **+57%** |
| Beat the index | 95% | 100% |
| +32% or more | 55% | 84% |
| +100% or more | 9% | 17% |
| Worst | −11% | +7% |
| Best | +315% | +309% |
| −20% or worse | never | never |

### The three past contests

| Contest | Window | Portfolio | Index | **vs index** | Relative P&L | Trades | Win rate | Max drawdown | Place on real leaderboard |
|---|---|---|---|---|---|---|---|---|---|
| 2023 | 16 Oct – 17 Nov | +43.9% | +4.3% | **+39.7%** | +$397,000 | 102 | 76% | −3.5% | **about 2nd** (3rd had +$321k) |
| 2024 | 14 Oct – 15 Nov | +314.1% | −1.2% | **+315.3%** | +$3,153,000 | 119 | 82% | 0% (no losing day) | **1st** (winner had +$1.68M) |
| 2025 | 13 Oct – 14 Nov | +61.3% | +0.3% | **+61.0%** | +$610,000 | 107 | 74% | −3.6% | **about 4th** (3rd had +$1.19M) |

### Year by year

| Year | Trades | Trade win rate | Day win rate | Average day vs index | Max drawdown |
|---|---|---|---|---|---|
| 2013 | 523 | 56% | 63% | +0.31% | −9.9% |
| 2014 | 904 | 64% | 74% | +0.87% | −5.9% |
| 2015 | 1,017 | 64% | 74% | +1.75% | −11.8% |
| 2016 | 459 | 64% | 65% | +0.57% | −6.3% |
| 2017 | 824 | 62% | 71% | +0.71% | −4.2% |
| 2018 | 922 | 59% | 67% | +0.80% | −17.2% |
| 2019 | 929 | 63% | 72% | +1.08% | −8.8% |
| 2020 | 990 | 69% | 81% | +1.93% | −5.8% |
| 2021 | 1,002 | 78% | 86% | +2.45% | −4.6% |
| 2022 | 705 | 64% | 70% | +1.07% | −15.3% |
| 2023 | 914 | 71% | 78% | +1.42% | −5.2% |
| 2024 | 989 | 73% | 82% | +2.08% | −10.3% |
| 2025 | 927 | 72% | 82% | +1.90% | −14.8% |
| 2026 (to Oct) | 744 | 74% | 82% | +2.61% | −9.4% |

Positive in every year.

### By market

| Market | Trades | Win rate | Average trade |
|---|---|---|---|
| Taiwan | 4,759 | 70% | +1.7% |
| China main board | 3,678 | 70% | +2.5% |
| China ChiNext / STAR | 1,049 | 68% | +2.9% |
| Korea | 1,023 | 57% | +1.8% |
| Japan | 541 | 50% | +1.4% |
| India | 465 | 82% | +2.0% |
| Saudi Arabia | 62 | 73% | +2.0% |
| Europe, Hong Kong, others | 272 | 33–45% | about 0% or negative |

---

## 5. Statistical tests

| Test | What it asks | Result |
|---|---|---|
| Newey-West t-test, 2013–2022 | Is the average daily gain vs the index above zero? | +1.15% per day, t = 19.8, **p < 10⁻⁸⁰** |
| Newey-West t-test, **2023–2026 holdout** | Same, on data never used to build it | +1.96% per day, t = 17.2, **p < 10⁻⁶⁵** |
| Bootstrap 95% confidence interval, holdout | Range for the true daily gain | **+1.70% to +2.25%** per day |
| Random-sampling test (1,000 runs) | Does picking the same number of stocks **at random from the same candidates** do as well? | **p = 0.001**. Random picks lose (median −13% / −4% / −9% in the 2023 / 2024 / 2025 contests) and **never** reached top 3 |
| Deflated Sharpe ratio | Does it survive the fact that **37 variants** were tried along the way? | **1.00**: the edge is far beyond what trying many variants could produce |
| Development vs holdout | Did it hold up on unseen years? | Yes. The holdout was **stronger** (+1.96% vs +1.15% per day) |

The random-sampling, bootstrap-interval and deflated-Sharpe rows were computed on the "best 5 across all markets" version of the same model. The t-tests are for the followable rule.

---

## 6. How the engine was developed

Each round was chosen on 2013–2022 results only, then checked on 2023–2026.

| Version | Change | 2023 | 2024 | 2025 |
|---|---|---|---|---|
| Momentum (first plan) | Classic stock picking, top 5 held | −2% | +26% | −24% |
| "Tail hunter" model | Model for stocks likely to rise 50%+ in 5 weeks, top 5 held | −20% | +38% | −5% |
| Limit-up chase (rule) | Buy China 2-day limit-up streaks | +5% | +208% | +35% |
| Jump Engine v2 | Model across all markets, realistic entry | +2% | +342% | +40% |
| v3 | Intraday features (open/high/low) + Japan limits | +30% | +305% | +58% |
| Sell at the open | Exit at the next open instead of the close | +39% | +326% | +73% |
| v5 | Model trained on the actual trade return | +38% | +442% | +92% |
| v6 | Larger model | +43% | +451% | +89% |
| **v7** | **India + Saudi Arabia added; look-ahead leak fixed** | **+61%** | **+475%** | **+82%** |
| **Followable rule (v7)** | **Fixed cutoff, buy as each market closes** | **+40%** | **+315%** | **+61%** |

**Tested and rejected:**

| Idea | Result |
|---|---|
| US stocks, including biotech and semiconductors | After a jump, the next trade averages +0.0–0.2%, less than the 0.6% cost. US jumps happen at the news, with no limit holding demand back |
| Google TimesFM 3 forecasts | Adds nothing on top of the engine (p = 0.23) |
| Microsoft Aurora | Weather model, not relevant to stock jumps |
| Only the "strong" markets | Lower development-period result |
| Lower cutoffs (25th or 10th percentile) | Early markets fill the slots with weaker picks |
| Stop-losses, one stock per theme, weekly re-ranking (earlier models) | No significant improvement |

**Top 3 in all three years was not reached:** 2025 is about 4th. The engine could be tuned until 2025 also shows top 3, but that would only fit it to that one window and make it less reliable for 2026, so we didn't.

---

## 7. Daily playbook (times in IST)

| When | Action |
|---|---|
| ~06:00 | `python research/update_data.py` refreshes all prices (~15 minutes) |
| ~10:30 | `python research/live_screen.py TW --value <current portfolio value>` (Taiwan) |
| ~11:30 | `python research/live_screen.py KR JP --value ...` (Korea, Japan) |
| **~12:00** | `python research/live_screen.py CN --value ...` (**China, most picks**) |
| ~13:00 | `python research/live_screen.py HK --value ...` (Hong Kong) |
| ~15:00 | `python research/live_screen.py IN --value ...` (India) |
| ~17:00 (Sun–Thu) | `python research/live_screen.py SA --value ...` (Saudi Arabia) |
| ~20:30 (21:30 from 26 Oct) | `python research/live_screen.py EU --value ...` (Europe) |
| After each market's close | Enter **sell orders** for that market's positions so they fill at the next open |

- **Buy right away:** enter each listed stock in **TMSG** with the **exact WLS ticker** printed (for example `300413 C2 Equity`). On the Terminal, check it's still locked at its limit.
- **Slots are tracked:** the screen remembers today's used slots (`results/live_state_<date>.json`).
- **If Yahoo is unavailable:** export today's WLS movers from **EQS** (columns Ticker, Open, High, Low, Last Price, Volume) and run with `--file export.xlsx`.
- **Market hours:** see [EXCHANGE_HOURS_IST.md](EXCHANGE_HOURS_IST.md).

### First trade: the $10,000 test
Shortly before the China close (about 12:15 IST), buy **$10,000** of one WLS A-share locked at its limit. About 20 minutes later, check the fill price in TMSG (**Networks > Show History**).

| Fill price | Meaning |
|---|---|
| The limit price, same day | Strategy confirmed. Go full size the next day |
| Next day's open | The edge doesn't exist in the simulator. Don't use this strategy |

---

## 8. What Bloomberg confirmed (helpdesk H#1339482361)

- Orders fill at the **first available price after submission (the next tick)**, on the stock's home exchange, **Chinese stocks included**.
- An order placed while the market is closed fills at its **next open**.
- Use tickers **exactly as they appear in the WLS index**.
- **No limit on trading frequency.**
- The 20% cap is **20% of current portfolio value** and grows with it. Positions may drift above 20% through price gains.

---

## 9. Risks and limits

1. **The fill assumption is everything.** This edge exists only because the simulator fills locked stocks at the limit price. The $10,000 test is mandatory.
2. **The numbers are far better than any real-market strategy.** A Sharpe of 10 is a sign of the simulator effect, not genius. Expect worse live results than the backtest.
3. **Bad stretches happen.** Drawdowns of 15–17% occurred in 2018, 2022 and 2025. A five-week window has lost up to 11% vs the index.
4. **Data:** prices come from Yahoo Finance, not Bloomberg. Delisted stocks are missing. About 70 WLS stocks couldn't be matched.
5. **Execution:** orders must go in during the final minutes before each close. The Terminal shows prices 20 minutes late, so check the stock is still locked.
6. **Fairness:** the strategy breaks no written rule, but it relies on how the simulator fills orders. The team should be comfortable explaining it if asked.
7. **No guarantee:** past contests are not this contest. 2023-style quiet markets give much smaller results than 2024-style hot ones.

---

## 10. Files

| File | Purpose |
|---|---|
| `research/live_screen.py` | Daily screener: which stocks to buy now |
| `research/update_data.py` | Morning price refresh |
| `research/train_final.py` | Retrains the live model on all history |
| `results/final_model.joblib`, `results/final_threshold.json` | Live model and cutoff |
| `research/run_jump_engine*.py` | Engine development, v1–v7 |
| `research/sequential_rule.py` | The followable rule backtest |
| `research/full_stats.py` | All statistics in this document |
| `results/full_stats*.csv` | Statistics, yearly table, contests, every trade |
| `research/data.py`, `download_ohlc.py`, `map_missing.py`, `fetch_sectors.py` | Data downloads |
| [LIMIT_UP_STRATEGY.md](LIMIT_UP_STRATEGY.md) | Earlier limit-up research note |
| [EXCHANGE_HOURS_IST.md](EXCHANGE_HOURS_IST.md) | Trading hours of every WLS exchange in IST |
