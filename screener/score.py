"""“全市场”页的总分（0~100）：5 项各 20 分，按当天在“通过基础过滤”的股票里的排名给分，最好的 20 分，最差的接近 0 分。

  low_turn   低换手      20 日平均换手率越低越好
  low_amt    成交额小    20 日平均成交额越小越好
  dip        跌得多      收盘离 20 日均线越低越好
  earn       扣非改善    最新单季扣非净利润比去年同期多出来的钱 ÷ 总市值，越大越好
  rev        营收增长    最新单季营收同比，越大越好
没有数据的那一项给一半（10 分）。没通过基础过滤的不打分。

选法和检验：scripts/score_test.py、reports/score_test.md。它适合用来避开差股票，不是买入信号，也不参与任何策略的买卖。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import fundpanel, store

PARTS = ["low_turn", "low_amt", "dip", "earn", "rev"]
EACH = 20


def factors(w: dict, qfq: pd.DataFrame, fund: dict, cfg: dict, live: bool = False) -> dict:
    """五项的原始值（宽表），都已调成越大越好。live=True 时最新财报公布即用。"""
    c, v = w["close"], w["volume"]
    d, codes = c.index, list(c.columns)
    amt = v * 100 * qfq
    fin = fundpanel._read("fin_q").dropna(subset=["equity"]).sort_values(["code", "period"]).dropna(subset=["rev_q"]).copy()
    fin["avail"] = fin["period"].map(fundpanel.avail_date)
    if live:
        fin["avail"] = fin["avail"].where(fin["avail"] <= d[-1], d[-1])
    y = fin["rev_q"] / fin.groupby("code")["rev_q"].shift(4) - 1
    fin["rev_yoy"] = y.where(np.isfinite(y))
    tmv = qfq * store.read_meta("shares").set_index("code")["total_shares"].reindex(codes).values
    return {"low_turn": -(amt / fund["float_mv"]).rolling(20, min_periods=10).mean(),
            "low_amt": -amt.rolling(20, min_periods=10).mean(),
            "dip": -(c / c.rolling(20, min_periods=20).mean() - 1),
            "earn": fundpanel.pe_inputs(d, codes, cfg, live=live)["dedt_yoy"] / tmv,
            "rev": fundpanel._asof_wide(fin, "rev_yoy", d, codes).clip(-1, 5)}


def score(F: dict, filt: pd.DataFrame, when) -> pd.DataFrame:
    """某一天的分数：index = 通过过滤的股票，列 = 五项各自的分和 total。"""
    ok = filt.loc[when].fillna(False).astype(bool)
    out = pd.DataFrame({k: F[k].loc[when].where(ok).rank(pct=True)[ok].fillna(.5) * EACH for k in PARTS})
    out["total"] = out.sum(axis=1)
    return out
