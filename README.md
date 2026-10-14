# Bloomberg Global Trading Challenge 2026: research

Strategy research for the 2026 Bloomberg Global Trading Challenge.

- **[STRATEGY.md](STRATEGY.md):** the Jump Engine, covering how stocks are picked, every backtest result, the statistical tests and the daily playbook. **Start here.**
- [EXCHANGE_HOURS_IST.md](EXCHANGE_HOURS_IST.md): trading hours of every WLS exchange in India time.
- [LIMIT_UP_STRATEGY.md](LIMIT_UP_STRATEGY.md): the earlier limit-up research note.

## Setup

1. **Python packages:** Python 3.11+ with `pandas numpy scipy statsmodels scikit-learn yfinance arch pyarrow joblib requests`.
2. **WLS constituent list:** export it from the Terminal and save it in the project root as `WLS as of Oct 05 2026.xlsx` (columns Ticker, Name, Weight, Shares, Price). It's Bloomberg data, so it isn't in this repository.
3. **Price data:** rebuild it (not stored here, ~1.2 GB):
   ```
   python research/data.py bench
   python research/data.py us
   python research/data.py intl
   python research/download_ohlc.py intl
   python research/download_ohlc.py us
   python research/map_missing.py
   ```
4. **Daily routine:** each morning run `python research/update_data.py` and then `python research/update_asia.py`. Before each close run `python research/live_screen.py <TW|KR|CN> --live --value <portfolio value>`. See STRATEGY.md, section 7.

The trained live model (`results/final_model.joblib`) and its cutoff are included, so steps 3 and 4 are enough to run the daily screen.
