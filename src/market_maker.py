"""Avellaneda-Stoikov style quoting on volume bars.

Timing is the whole point here. Quotes for bar t are set from the close of bar t-1.
They fill only if the market then trades strictly through them during bar t.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Params:
    risk_aversion: float   # how hard quotes lean against inventory, in units of volatility
    half_spread: float     # quote distance, in units of volatility
    alpha_weight: float    # trust in the order flow signal, 0 switches it off


@dataclass(frozen=True)
class Result:
    equity: np.ndarray     # dollars after each bar, marked at the close
    volume: float          # dollars traded through our quotes
    fills: int
    inventory: np.ndarray

    @property
    def pnl(self) -> float:
        return float(self.equity[-1])


def volatility(close: np.ndarray, span: int = 100) -> np.ndarray:
    """Exponentially weighted bar volatility, known at each close."""
    r2 = np.concatenate([[0.0], np.diff(np.log(close))]) ** 2
    out, v, a = np.empty(len(r2)), 0.0, 2 / (span + 1)
    v = float(r2[1]) if len(r2) > 1 else 0.0      # start from the first return, not from future ones
    for i, x in enumerate(r2):
        v = (1 - a) * v + a * x if i > 1 else v
        out[i] = v
    return np.sqrt(out)


def simulate(high, low, close, alpha_bp, p: Params, fee_bp: float = 0.0,
             size: float = 0.1, max_inventory: float = 1.0) -> Result:
    """alpha_bp[t] is the forecast for bar t+1, made at the close of bar t."""
    vol = volatility(close)
    cash = inv = volume = 0.0
    fills = 0
    fee = fee_bp / 1e4
    n = len(close)
    equity, held = np.zeros(n), np.zeros(n)
    for t in range(1, n):
        ref, v = close[t - 1], vol[t - 1]
        centre = ref * (1 + p.alpha_weight * alpha_bp[t - 1] / 1e4 - p.risk_aversion * v * inv / max_inventory)
        bid = min(centre * (1 - p.half_spread * v), ref)      # post-only: never cross the last price
        ask = max(centre * (1 + p.half_spread * v), ref)
        buy = low[t] < bid and inv + size <= max_inventory + 1e-9
        sell = high[t] > ask and inv - size >= -max_inventory - 1e-9
        if buy:
            cash -= bid * size * (1 + fee); inv += size; volume += bid * size; fills += 1
        if sell:
            cash += ask * size * (1 - fee); inv -= size; volume += ask * size; fills += 1
        equity[t], held[t] = cash + inv * close[t], inv
    return Result(equity, volume, fills, held)
