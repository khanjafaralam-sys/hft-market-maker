# BTC Market Maker: finding the bug behind a $9,664 profit

A market-making backtest on 90 million Binance trades. My first version reported a profit. It was wrong. This version finds out why and tests the idea properly.

## What went wrong in version one

The first version reported **+$9,664.89** on five days of BTCUSDT. It set its quotes at the *start* of each bar using the order flow of that *whole* bar, so it was trading on the future.

| Same data, same settings | Profit |
|---|---|
| As first published | +$9,665 |
| Signal delayed by one bar, nothing else changed | **-$17,923** |

With the timing fixed, none of the 64 settings in the original search made money. It had two more problems: settings were picked on the same days used to report the result, and there were no fees.

## The result now

Fit on 10 days, settings chosen on the next 4, judged once on the last 6 (15 to 20 June 2026). Order size 0.1 BTC, position limit 1 BTC.

| Fee per fill | Profit on unseen days | Winning days |
|---|---|---|
| 0 bp | -$555 | 2 of 6 |
| 1 bp | -$1,087 | 2 of 6 |
| 2 bp | -$1,632 | 1 of 6 |
| 10 bp (Binance's standard spot rate) | -$5,800 | 0 of 6 |

![Profit on unseen days by fee](results/test_pnl.png)

- **The strategy loses even with free trading.** Only 3 of 48 settings made money on the test days at zero fees, and picking those afterwards would repeat the original mistake.
- **The signal is real but small.** Order flow calls the next bar's direction 56.7% of the time. Simply following the last move gets 55.4%.
- **Adverse selection wins.** Each fill loses about 1 bp before fees: quotes get hit just before the price moves through them.

## How it works

| File | Job |
|---|---|
| `src/data.py` | Downloads public Binance trades and builds a bar for every 10 BTC traded |
| `src/signal_model.py` | Ridge regression on order flow imbalance and recent returns |
| `src/market_maker.py` | Avellaneda-Stoikov style quotes, skewed by inventory and signal |
| `run.py` | Fits, selects, tests once, and writes `results/` |

The tests check that changing the future never changes the past, that a bar's own signal is never used inside that bar, and that fees and fills add up.

## Run it

```
pip install -r requirements.txt
python run.py            # downloads a few hundred MB the first time
python -m pytest
```

## Limits

- Fills are judged from trade prices, since there is no free order book history. A fill needs a trade strictly through the quote. Queue position and latency are not modelled.
- Six test days is a short sample.
- Trade prices bounce between bid and ask, which flatters any short-term hit rate.

Research and education only, not trading advice. Rebuilt with Claude Code as a coding partner.
