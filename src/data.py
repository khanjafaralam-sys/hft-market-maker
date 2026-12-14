"""Download Binance's public BTCUSDT trade files and turn them into 10 BTC volume bars."""
import asyncio
import io
import zipfile
from datetime import date, timedelta
from pathlib import Path

import aiohttp
import polars as pl

SYMBOL = "BTCUSDT"
BAR_BTC = 10.0
START, END = date(2026, 6, 1), date(2026, 6, 20)
BARS = Path(__file__).resolve().parents[1] / "data" / "bars"
URL = "https://data.binance.vision/data/spot/daily/aggTrades/{s}/{s}-aggTrades-{d}.zip"
COLUMNS = ["id", "price", "qty", "first_id", "last_id", "timestamp", "is_buyer_maker", "best_match"]


def days() -> list[date]:
    return [START + timedelta(days=i) for i in range((END - START).days + 1)]


def volume_bars(trades: pl.DataFrame, bar_btc: float = BAR_BTC) -> pl.DataFrame:
    """One bar for every `bar_btc` traded. Order flow imbalance is buyer minus seller volume."""
    return (
        trades.with_columns(
            signed=pl.when(pl.col("is_buyer_maker")).then(-pl.col("qty")).otherwise(pl.col("qty")),
            bar=(pl.col("qty").cum_sum() // bar_btc).cast(pl.Int64),
        )
        .group_by("bar", maintain_order=True)
        .agg(
            open_time=pl.col("timestamp").first(),
            close_time=pl.col("timestamp").last(),
            high=pl.col("price").max(),
            low=pl.col("price").min(),
            close=pl.col("price").last(),
            ofi=pl.col("signed").sum(),
            trades=pl.len(),
        )
        .drop("bar")
    )


async def fetch(session: aiohttp.ClientSession, gate: asyncio.Semaphore, d: date) -> None:
    out = BARS / f"{d}.parquet"
    if out.exists():
        return
    async with gate, session.get(URL.format(s=SYMBOL, d=d)) as r:
        r.raise_for_status()
        raw = await r.read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        trades = pl.read_csv(z.read(z.namelist()[0]), has_header=False, new_columns=COLUMNS)
    bars = volume_bars(trades).with_columns(day=pl.lit(str(d)), raw_trades=pl.lit(trades["last_id"][-1] - trades["first_id"][0] + 1))
    bars.write_parquet(out)
    print(f"{d}: {trades.height:,} aggregated trades -> {bars.height:,} bars")


async def download() -> None:
    BARS.mkdir(parents=True, exist_ok=True)
    gate = asyncio.Semaphore(4)
    async with aiohttp.ClientSession() as s:
        await asyncio.gather(*(fetch(s, gate, d) for d in days()))


def load() -> pl.DataFrame:
    return pl.concat([pl.read_parquet(BARS / f"{d}.parquet") for d in days()])


if __name__ == "__main__":
    asyncio.run(download())
