import numpy as np
import polars as pl
import pytest

from src.data import volume_bars
from src.market_maker import Params, simulate, volatility
from src.signal_model import features, next_return


def market(n=600, seed=0):
    r = np.random.default_rng(seed)
    c = 60000 * np.exp(np.cumsum(r.normal(0, 3e-4, n)))
    w = np.abs(r.normal(0, 2e-4, (2, n))) * c
    return c + w[0], c - w[1], c, r.normal(0, 1, n)


P = Params(1.0, 0.5, 1.0)


def test_future_never_changes_the_past():
    h, l, c, a = market()
    cut = 400
    h2, l2, c2, a2 = (x.copy() for x in (h, l, c, a))
    for x in (h2, l2, c2):
        x[cut:] *= 1.05
    a2[cut:] = 99
    np.testing.assert_array_equal(simulate(h, l, c, a, P).equity[:cut], simulate(h2, l2, c2, a2, P).equity[:cut])
    np.testing.assert_array_equal(volatility(c)[:cut], volatility(c2)[:cut])
    f = lambda c, o: features(o, c, np.ones(len(c)))[:cut]
    np.testing.assert_array_equal(f(c, a), f(c2, a2))


def test_signal_from_the_same_bar_is_not_used():
    """The bug in the first version: bar t's quotes must ignore bar t's own signal."""
    h, l, c, a = market()
    a2 = a.copy()
    a2[300] = 500
    e, e2 = simulate(h, l, c, a, P), simulate(h, l, c, a2, P)
    np.testing.assert_array_equal(e.equity[:301], e2.equity[:301])


def test_fees_and_accounting():
    h, l, c, a = market()
    free, paid = simulate(h, l, c, a, Params(0, 0.5, 0)), simulate(h, l, c, a, Params(0, 0.5, 0), fee_bp=10)
    assert free.fills == paid.fills > 0
    assert free.pnl - paid.pnl == pytest.approx(free.volume * 10 / 1e4)
    assert np.abs(free.inventory).max() <= 1.0 + 1e-9


def test_touching_the_quote_is_not_a_fill():
    c = np.array([100.0, 101, 100, 100]); flat = np.zeros(4)
    p = Params(0, 0, 0)                                  # quotes sit exactly at the last close
    assert simulate(np.array([100.0, 101, 101, 100]), np.array([100.0, 101, 101, 100]), c, flat, p).fills == 1


def test_volume_bars_and_target():
    t = pl.DataFrame(dict(price=[1.0, 2, 3, 4], qty=[6.0, 5, 5, 5], timestamp=[1, 2, 3, 4], is_buyer_maker=[True, False, False, True]))
    b = volume_bars(t)
    assert b["ofi"].to_list() == [-6, 10, -5] and b["close"].to_list() == [1, 3, 4]
    y = next_return(np.array([100.0, 101.0]))
    assert y[0] == pytest.approx(np.log(1.01) * 1e4) and np.isnan(y[1])
