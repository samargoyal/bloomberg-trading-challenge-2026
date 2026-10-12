# The Limit-Up Strategy

Bloomberg Global Trading Challenge 2026 · trading 12 Oct – 13 Nov 2026

---

## How to read the numbers

The contest ranks teams on **Relative P&L**: how much more money you made than the WLS index would have made with the same $1,000,000.

Every "vs index" number in this file means the same thing:

> **"+35% vs index"** = we beat the index by 35 percentage points.
> On $1,000,000 that is about **+$350,000** in the leaderboard's *Relative* column.

- **Positive** = we beat the index.
- **Zero** = we tied with the index.
- **Negative** = the index beat us.

---

## 1. The idea in three sentences

1. Chinese A-share stocks are not allowed to rise more than **10%** in a day (**20%** on the ChiNext and STAR boards). A stock that closes at that cap is called **limit-up**.
2. When a stock closes limit-up **two or more days in a row**, buyers still want more than the cap allows, so it tends to keep rising the next day.
3. We buy those stocks every day and hold each one only for as long as the streak continues.

## 2. The rules

Every trading day, near the end of the China session (14:30–15:00 Beijing time):

1. **Find** WLS A-shares that are at their daily limit for the **2nd day in a row or longer**.
2. **Buy** up to **5** of them at **20%** of the portfolio each, starting with the longest streaks.
3. **Next day:** sell, unless the stock is at its limit again, in which case keep it.
4. **Repeat** every day for the five weeks.

This fits the written contest rules: long only, no leverage, WLS stocks only, at most 20% in one stock.

---

## 3. Backtest results

We simulated the contest **711 times**, once for every five-week period starting each week from 2012 to 2025, using the rules above and starting with $1,000,000 each time.

### What happened

| Result | How often | In plain words |
|---|---|---|
| **Beat the index** | **93%** | about 9 times out of 10 |
| Beat it by **+20%** or more | 66% | about 2 times out of 3 |
| Beat it by **+60%** or more | 39% | about 2 times out of 5 |
| **Doubled** the index's result (+100%) | 25% | about 1 time in 4 |
| Beat it by **+300%** or more | 4% | about 1 time in 25 |

| Typical outcome | vs index | On $1M (Relative P&L) |
|---|---|---|
| **Middle result (median)** | **+39%** | about **+$390,000** |
| Average result | +76% | about +$760,000 |
| Worst result | −16% | about −$160,000 |
| Best result | +659% | about +$6,590,000 |

The average is much higher than the middle result because a few periods were enormous.

### The real contest dates in past years

Each row starts with $1,000,000 in the five-week period that begins closest to 12 October.

| Year | $1M became | Global index did | **We beat the index by** | Relative P&L |
|---|---|---|---|---|
| 2012 | $990,000 | −3.9% | **+2.9%** | +$29,000 |
| 2013 | $1,277,000 | +3.5% | **+24.2%** | +$242,000 |
| 2014 | $1,404,000 | +7.6% | **+32.8%** | +$328,000 |
| 2015 | $2,428,000 | −1.9% | **+144.7%** | +$1,447,000 |
| 2016 | $3,655,000 | +0.3% | **+265.2%** | +$2,652,000 |
| 2017 | $2,026,000 | −0.3% | **+102.9%** | +$1,029,000 |
| 2018 | $1,449,000 | −1.0% | **+45.9%** | +$459,000 |
| 2019 | $1,067,000 | +4.8% | **+1.9%** | +$19,000 |
| 2020 | $1,506,000 | +5.4% | **+45.2%** | +$452,000 |
| 2021 | $1,381,000 | +6.4% | **+31.7%** | +$317,000 |
| 2022 | $1,120,000 | +12.1% | **0.0%** (tie) | $0 |
| 2023 | $1,079,000 | +2.7% | **+5.2%** | +$52,000 |
| 2024 | $3,090,000 | +0.7% | **+208.3%** | +$2,083,000 |
| 2025 | $1,351,000 | +0.3% | **+34.9%** | +$349,000 |

**Summary:**

- **Beat the index in 13 of 14 years** and tied in 2022.
- **2024:** about +$2.08M relative. The real 2024 winner made +$1.68M, so this would have **finished 1st**.
- **2025:** about +$349k relative. That would have placed **around 7th globally**; the winner made +$4.10M.
- **2023:** only +$52k. The winner made +$637k, so this would not have placed near the top.

### Why it works, day by day

We looked at every day from 2012 to 2025 when a WLS A-share had hit its limit 2 days in a row (2,598 days, about 4 stocks per day):

| Next day after a 2-day limit-up streak | Result |
|---|---|
| Average gain, above the Chinese market | **+4.6%** |
| Days the stock went up | **82%** |
| Same test, 2021–2025 only | +3.4% per day |

A gain of 3–5% a day, repeated over 25 trading days, compounds into the large five-week results above. No single stock has to go up 10 times.

### Is it just luck? (p-value)

The **p-value** answers: *if this pattern were pure luck, how likely is a result this strong?*

| Test | p-value | Meaning |
|---|---|---|
| Is the average next-day gain above zero? | **below 0.001** | less than 1 chance in 1,000 that it's luck |
| Does it beat randomly chosen Chinese stocks bought on the same days? | **0.005** | random stocks never matched it in 200 tries |

The usual standard is p < 0.05 (1 in 20). This passes by a wide margin, so the pattern is real **in the historical data**.

---

## 4. Example: October 2015, day by day

| Date | What we held (days in a row at the limit) | Next day | Portfolio |
|---|---|---|---|
| 9 Oct | Hengtong Optic, Ingenic Semiconductor + 3 more | +5.2% | $1.05M |
| 15 Oct | Hithink RoyalFlush (4), AECC Aero-Engine + 2 more | +8.0% | $1.27M |
| 19 Oct | Hithink RoyalFlush (6), Fastprint Circuit + 3 more | +4.5% | $1.39M |
| 20–22 Oct | only 1–2 stocks qualified each day | about 0% | $1.40M |
| 27 Oct | Andon Health (4), Unisplendour + 3 more | +5.6% | $1.55M |
| 4 Nov | Lingyi iTech (4), Ningbo Jifeng | **+10.0%** | $1.89M |
| 5 Nov | Lingyi iTech (5) + 3 brokerage stocks | +7.7% | $2.03M |
| 10 Nov | Hangzhou Turbine (5), Tianqi Lithium + 3 more | +6.0% | $2.39M |
| 12 Nov | last day | −2.6% | **$2.43M** |

- **Trades:** 58 different stocks in five weeks, each held for only a few days.
- **Win rate:** held stocks went up the next day **76%** of the time.
- **Best holdings:** Hithink RoyalFlush (+48% over 5 days), Andon Health (+42%), Hangzhou Turbine (+42%).
- **Final:** $1M → **$2.43M** while the global index fell 1.9%, so we beat it by **+145%** (about **+$1.45M** relative).

China was rebounding after its 2015 market crash, so speculative buying was intense and limit-up streaks were common.

---

## 5. How it compares with everything else we tested

| Strategy | Chance of beating the index by +60% in five weeks | Typical (median) result vs index |
|---|---|---|
| Five random stocks | about 0% | about 0% |
| Momentum, top 5 stocks | about 1% | about 0% |
| Machine-learning "big mover" model, top 5 | about 2–3% | +1% to +2% |
| **Limit-up strategy** | **about 39%** | **about +39%** |

---

## 6. The catch: read this before using it

1. **It may not work in the real market.** When a stock is stuck at its limit, almost nobody is willing to sell, so a real buy order at the close usually **doesn't get filled**. That is exactly why the next day looks so good. The backtest assumes our order *was* filled at the limit price.
2. **Everything depends on Bloomberg's simulator.** If TMSG fills our order at the limit price, the strategy should work in the contest. If it holds the order until the next morning, the stock has usually already jumped and the edge disappears. **We have not confirmed this yet.**
3. **Order timing.** Orders must go in before the China close (15:00 Beijing). Orders placed after the close may fill at the next day's price.
4. **Trading costs are not included.** Daily trading at about 0.3% per trade would lower a five-week result by very roughly 10 percentage points. It stays strongly positive.
5. **Leftover money.** On days with fewer than 5 qualifying stocks, the simulation assumes the unused money tracks the Chinese market. In the contest we would need to hold something similar, because idle cash loses to the index when the index rises.
6. **Fairness.** The strategy breaks no written rule, but it profits from how the simulator fills orders rather than from real investing skill. Make sure the organizers are fine with it before relying on it.
7. **We can't see past winners' trades.** That they used this approach is our best explanation of their results, not a confirmed fact.
8. **Data source.** Prices are from Yahoo Finance, not Bloomberg, and stocks that have since been delisted are not included.

---

## 7. Next steps

1. **Confirm with Bloomberg** how TMSG fills orders for stocks stuck at their daily limit, and that the approach is allowed.
2. **Test with $10,000.** Shortly before 15:00 Beijing time, buy one WLS A-share that is at its limit. Check the fill price in TMSG under **Networks > Show History**.
   - **Filled at the limit price** → the strategy should work in the contest.
   - **Filled the next day at a higher price** → the edge is gone. Switch to the "big mover" model.
3. **If it works:** build a daily screen on the Terminal with **EQS** (WLS members, China A-shares, at the limit today and yesterday) and follow the rules in section 2 every day.

---

## Files

| File | What it contains |
|---|---|
| `research/limitup_test.py` | The backtest and contest simulation |
| `research/reverse_engineer.py` | Analysis of what 2025's winner could have held |
| `results/limitup_tests.csv` | Next-day statistics |
| `results/limitup_contest_sim.csv` | All 711 simulated five-week contests |
