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

import numpy as np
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
    """存某一天的日线。同一天再存时，这次没取到的股票保留上次的，不会越存越少。"""
    d = DAILY / f"{day.year}"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{day:%Y%m%d}.parquet"
    if p.exists():
        old = pd.read_parquet(p)
        df = pd.concat([old[~old["code"].isin(set(df["code"].astype(str)))], df[[c for c in old.columns if c in df.columns]]], ignore_index=True)
    _clean(df).to_parquet(p, index=False, compression="zstd")
    return p


def hist_wide(kind: str, dates, codes) -> pd.DataFrame:
    """data/meta/shares_hist 里的历史台阶（kind: factor 复权因子 / fshares 流通股本）做成宽表。第一个台阶之前用第一个值。没有的为 NaN。"""
    t = read_meta("shares_hist")
    dates = pd.DatetimeIndex(dates)
    if t.empty:
        return pd.DataFrame(float("nan"), index=dates, columns=codes)
    t = t[t["kind"] == kind]
    w = t.assign(date=pd.to_datetime(t["date"]).astype(dates.dtype)).pivot(index="date", columns="code", values="value").reindex(columns=codes)
    return w.reindex(w.index.union(dates)).ffill().bfill().reindex(dates)


def update_hist(day, factor: pd.Series, fshares: pd.Series) -> int:
    """每天收盘后：复权因子变化 > 0.3% 或流通股本变化 > 1% 的，在 shares_hist 里加一个台阶。返回新增个数。"""
    t = read_meta("shares_hist")
    if t.empty:
        return 0
    t = t[pd.to_datetime(t["date"]) < pd.Timestamp(day)]
    last = t.sort_values("date").drop_duplicates(["code", "kind"], keep="last").set_index(["kind", "code"])["value"]
    new = []
    for kind, x, tol in (("factor", factor, .003), ("fshares", fshares, .01)):
        x = pd.to_numeric(x, errors="coerce").dropna()
        x = x[x > 0]
        old = last[kind].reindex(x.index) if kind in last.index.get_level_values(0) else pd.Series(index=x.index, dtype=float)
        ch = x[~((x / old - 1).abs() <= tol)]
        new.append(pd.DataFrame({"code": ch.index, "date": pd.Timestamp(day), "kind": kind, "value": ch.values}))
    new = pd.concat(new, ignore_index=True)
    if len(new):
        write_meta("shares_hist", pd.concat([t, new], ignore_index=True))
    return len(new)


def load_daily(start: str | pd.Timestamp = "2016-01-01", real: bool = True, factor: pd.Series | None = None) -> pd.DataFrame:
    """读取 start 之后的全部日线（后复权）。
    real=True：把历史成交量换算成"现在的股数"，这样 成交量 × 100 × 前复权价 = 当时真实的成交额，送股拆股前后的成交量也能直接比较。
    factor：换算用的最新因子（默认 factors.parquet；盘中有新除权时传入当天的）。"""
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
    df = df.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)
    if real and not df.empty:
        dates, codes = pd.DatetimeIndex(sorted(df["date"].unique())), sorted(df["code"].unique())
        h = hist_wide("factor", dates, codes)
        if factor is None:
            m = read_meta("factors")
            factor = m.set_index("code")["factor"] if not m.empty else pd.Series(dtype=float)
        k = (factor.reindex(codes) / h).values
        i, j = dates.get_indexer(df["date"]), pd.Index(codes).get_indexer(df["code"])
        x = k[i, j]
        df["volume"] = df["volume"] * np.where(np.isfinite(x) & (x > 0), x, 1.0)
    return df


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
