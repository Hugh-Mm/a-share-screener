"""防火门：全市场偏贵、而且沪深300 又在 20 周均线下方时关上；关着的时候，带防火门的做法到了调仓日就清仓（2026-12-24 加，只用在新的纸上账户）。

贵不贵：市净率的中位数，和它自己从 2005 年 6 月到上个月底的历史中位数比。只看已经过完的月份，不偷看以后。
只算 2016 年底以前上市的 2800 只左右（和研究时一样）：后来上市的科创板、创业板市净率天生高，混进来就没法和历史比。
市净率 = 股价 × 总股本 ÷ 最新一期净资产（按法定披露截止日才能用）；净资产为负、市净率 100 倍以上、当月没成交的不算。
测试见 reports/ideas_20261224.md。历史数据：data/meta/pb_median.csv（每月一行，当月那行每天收盘更新）。
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import fundpanel, store
from .fundamentals import avail_date

FILE = store.META / "pb_median.csv"
DOOR = store.DATA / "portfolio" / "door.json"


def history() -> pd.Series:
    x = pd.read_csv(FILE, dtype={"month": str})
    return pd.Series(x["pb"].values, index=x["month"].values)


def median_pb(close: pd.DataFrame, qfq: pd.DataFrame, shares: pd.DataFrame | None = None) -> float:
    """最后一天的市净率中位数（2016 年底以前上市的股票）。"""
    old = set(pd.read_parquet(store.DAILY / "2016.parquet", columns=["code"])["code"].unique())
    codes, day = [c for c in close.columns if c in old], close.index[-1]
    close, qfq = close[codes], qfq[codes]
    if shares is None:
        shares = store.read_meta("shares").set_index("code")
    fin = fundpanel._read("fin_q").dropna(subset=["equity"]).sort_values(["code", "period"])
    eq = fin[fin["period"].map(avail_date) <= day].groupby("code")["equity"].last().reindex(codes)
    traded = close[close.index >= day.replace(day=1)].notna().any()
    pb = (qfq.ffill().iloc[-1] * shares["total_shares"].reindex(codes) / eq.where(eq > 0)).where(traded)
    pb = pb[(pb > 0) & (pb < 100)]
    return float(pb.median()) if len(pb) > 1000 else float("nan")


def update(day: pd.Timestamp, pb: float) -> None:
    """记下这个月到今天为止的值，月底那天的就留作这个月的。"""
    if not np.isfinite(pb):
        return
    h = history()
    h.loc[day.strftime("%Y-%m")] = round(pb, 4)
    h = h.sort_index()
    pd.DataFrame({"month": h.index, "pb": h.values}).to_csv(FILE, index=False)


def state(day: pd.Timestamp, weak: bool) -> dict:
    """现在防火门是开是关。"""
    h = history()
    h = h[h.index < day.strftime("%Y-%m")]
    last, mid = float(h.iloc[-1]), float(h.median())
    return {"month": h.index[-1], "pb": last, "mid": mid, "rich": last > mid, "weak": bool(weak), "shut": bool(last > mid and weak)}


def door(last_rebalance: str | None, shut: bool, save: bool = True) -> dict:
    """带防火门的简单做法：只在简单做法的调仓日看一次门，两次调仓之间不变。"""
    d = json.loads(DOOR.read_text(encoding="utf-8")) if DOOR.exists() else {}
    if d.get("last_rebalance") != last_rebalance:
        d = {"last_rebalance": last_rebalance, "shut": bool(shut)}
        if save:
            DOOR.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return d
