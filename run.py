"""Choose settings on one week, judge them on another, and write results/."""
import asyncio
import json
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import data
from src.market_maker import Params, simulate
from src.signal_model import OrderFlowModel, features, next_return

# Fixed before the first run: 10 days to fit the signal, 4 to pick settings, 6 to judge them.
TRAIN, VALID = 10, 4
GRID = [Params(*g) for g in product((0.0, 0.5, 1.0, 2.0), (0.25, 0.5, 1.0, 2.0), (0.0, 0.5, 1.0))]
FEES = (0.0, 1.0, 2.0, 10.0)      # bp per fill. 10 is Binance's standard spot rate.
OUT = Path("results")


def main() -> None:
    asyncio.run(data.download())
    bars = data.load()
    names = sorted(bars["day"].unique().to_list())
    day = bars["day"].to_numpy()
    high, low, close, ofi = (bars[c].to_numpy().astype(float) for c in ("high", "low", "close", "ofi"))
    x, y = features(ofi, close, bars["trades"].to_numpy().astype(float)), next_return(close)
    train = np.isin(day, names[:TRAIN])
    valid = np.isin(day, names[TRAIN:TRAIN + VALID])
    test = np.isin(day, names[TRAIN + VALID:])
    y_fit = y.copy()
    y_fit[np.flatnonzero(train)[-1]] = np.nan          # this answer lies in the next period
    alpha = OrderFlowModel().fit(x[train], y_fit[train]).predict(x)

    ok = test & np.isfinite(y) & (y != 0)
    hit = lambda s: float(np.mean(np.sign(s[ok]) == np.sign(y[ok])))
    last = np.concatenate([[0.0], np.diff(close)])
    res = dict(days=[names[0], names[-1]], test_days=names[TRAIN + VALID:], bars=len(close), test_bars=int(test.sum()),
               raw_trades=int(bars.group_by("day").agg(data.pl.col("raw_trades").first())["raw_trades"].sum()),
               hit_rate=hit(alpha), hit_rate_last_move=hit(np.where(last == 0, 1, last)),
               correlation=float(np.corrcoef(alpha[ok], y[ok])[0, 1]), fees=[])

    run = lambda m, p, f: simulate(high[m], low[m], close[m], alpha[m], p, f)
    curves = {}
    for fee in FEES:
        best = max(GRID, key=lambda p: run(valid, p, fee).pnl)
        v, r = run(valid, best, fee), run(test, best, fee)
        ends = [np.flatnonzero(day[test] == d)[-1] for d in names[TRAIN + VALID:]]
        daily = np.diff(np.concatenate([[0.0], r.equity[ends]]))
        res["fees"].append(dict(fee_bp=fee, **vars(best), validation_pnl=v.pnl, test_pnl=r.pnl, fills=r.fills,
                                volume=r.volume, edge_bp=r.pnl / r.volume * 1e4 + fee if r.volume else 0.0,
                                winning_days=int((daily > 0).sum()), daily=daily.round(2).tolist()))
        curves[fee] = r.equity
    allp = [run(test, p, 0.0) for p in GRID]
    res["grid_test_no_fee"] = dict(profitable=sum(r.pnl > 0 for r in allp), total=len(GRID),
                                   median=float(np.median([r.pnl for r in allp])))
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))

    fig, ax = plt.subplots(figsize=(10, 5), dpi=120)
    for (fee, e), c in zip(curves.items(), ("#257de0", "#f47230", "#00b894", "#6a4ce2")):
        ax.plot(np.linspace(0, len(test_days := res["test_days"]), len(e)), e, color=c, lw=2, label=f"{fee:g} bp fee")
    ax.axhline(0, color="#666", lw=1); ax.grid(axis="y", color="#e6e6e3"); ax.spines[:].set_visible(False)
    ax.set_xlabel(f"Test days, {test_days[0]} to {test_days[-1]}"); ax.set_ylabel("Profit, $")
    ax.set_title("Market maker profit on unseen days, by fee", loc="left", fontweight="bold"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "test_pnl.png")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
