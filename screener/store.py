"""数据存储（Parquet，按"已结束年份一个文件、当年每天一个文件"分区）。

data/daily/2025.parquet          已结束年份：一次写入，之后不再改
data/daily/2026/20261218.parquet 当年：每个交易日一个小文件，只增不改
data/meta/factors.parquet        每只股票最新复权因子、最新不复权收盘价
data/meta/universe.parquet       股票列表（代码、名称）
data/meta/industry.parquet       申万一级行业
data/meta/index.parquet          沪深300 日线

日线价格存"后复权"价格：历史值不会因为分红送转而改变，所以文件只增不改，
Git 仓库每天只多一个小文件。需要真实价格时，用 真实价 = 后复权价 / 当前复权因子。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DAILY = DATA / "daily"
META = DATA / "meta"

COLS = ["date", "code", "open", "high", "low", "close", "volume"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[COLS].copy()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ms]")
    df["code"] = df["code"].astype(str)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype("float64")
    return df.sort_values(["code", "date"]).reset_index(drop=True)


def save_year(df: pd.DataFrame, year: int) -> None:
    DAILY.mkdir(parents=True, exist_ok=True)
    _clean(df).to_parquet(DAILY / f"{year}.parquet", index=False, compression="zstd")


def save_day(df: pd.DataFrame, day: pd.Timestamp) -> Path:
    d = DAILY / f"{day.year}"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{day:%Y%m%d}.parquet"
    _clean(df).to_parquet(p, index=False, compression="zstd")
    return p


def load_daily(start: str | pd.Timestamp = "2016-01-01") -> pd.DataFrame:
    """读取 start 之后的全部日线（后复权）。"""
    start = pd.Timestamp(start)
    files = []
    for p in sorted(DAILY.glob("*.parquet")):
        if int(p.stem) >= start.year:
            files.append(p)
    for d in sorted(x for x in DAILY.iterdir() if x.is_dir()) if DAILY.exists() else []:
        if int(d.name) >= start.year:
            files.extend(sorted(d.glob("*.parquet")))
    if not files:
        return pd.DataFrame(columns=COLS)
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df[df["date"] >= start]
    return df.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)


def compact_year(year: int) -> bool:
    """把某个已结束年份的每日小文件合并成一个年文件。"""
    d = DAILY / str(year)
    if not d.is_dir():
        return False
    files = sorted(d.glob("*.parquet"))
    parts = [pd.read_parquet(f) for f in files]
    yf = DAILY / f"{year}.parquet"
    if yf.exists():
        parts.insert(0, pd.read_parquet(yf))
    df = pd.concat(parts).drop_duplicates(["code", "date"], keep="last")
    save_year(df, year)
    for f in files:
        f.unlink()
    d.rmdir()
    return True


def read_meta(name: str) -> pd.DataFrame:
    p = META / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def write_meta(name: str, df: pd.DataFrame) -> None:
    META.mkdir(parents=True, exist_ok=True)
    df.reset_index(drop=True).to_parquet(META / f"{name}.parquet", index=False, compression="zstd")
