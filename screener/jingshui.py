"""净水回踩：在"静"的股票（低波动、低换手、低 PB）里，等周线向上时的缩量回调、放量站回 5 日线再买。

选股池（因子池）：
  基础过滤：非 ST、上市满 60 天、20 日均成交额 ≥ 3000 万、流通市值 ≥ 10 亿、30 天内无大额解禁、非连续 4 季扣非亏损
  三因子：20 日波动率（越小越好）、20 日换手率（越小越好）、账面市值比 BP（越大越好），
          各算池内百分位后等权平均，排前 pool_pct（默认 10%）进入因子池
买点：strategies.A2N 的 7 条（新版 A 去掉 60 日线，见 screener/strategy.py），且当天在因子池里
卖出（纸上交易用）：收盘涨幅 ≥ +25% 或持有满 60 个交易日，第二天开盘卖；不设止损

研究依据：reports/a2_increment.md、reports/small_account.md、reports/a2_ablation.md
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import fundpanel
from . import indicators as ind


def pool(w: dict, qfq: pd.DataFrame, fund: dict, res: dict, names: pd.Series, cfg: dict,
         shares: pd.DataFrame | None = None) -> pd.DataFrame:
    """最后一个交易日的因子池排名。返回 index=code，列：vol20, turn20, pb, score, rank, pct, in_pool。
    只含通过基础过滤的股票，按 rank 排序（1 = 最"静"）。"""
    J = cfg["jingshui"]
    c, v = w["close"], w["volume"]
    codes = c.columns
    last = c.index[-1]
    n = J.get("window", 20)
    tail = slice(-(n + 30), None)
    ct, vt, qt = c.iloc[tail], v.iloc[tail], qfq.iloc[tail]
    fmv = fund.get("float_mv")
    if fmv is None:
        return pd.DataFrame()
    fmv_t = fmv.iloc[tail]
    r = ct / ind.prev_valid(ct) - 1
    vol20 = r.rolling(n, min_periods=int(n * 0.75)).std().loc[last]
    turn20 = (vt * 100 * qt / fmv_t).rolling(n, min_periods=n // 2).mean().loc[last]

    fin = fundpanel._read("fin_q")
    equity = pd.Series(np.nan, index=codes)
    if not fin.empty:
        e = fin.dropna(subset=["equity"]).sort_values("period").groupby("code")["equity"].last()
        equity = e.reindex(codes)
    if shares is None:
        from . import store
        shares = store.read_meta("shares").set_index("code")
    total_mv = qfq.loc[last] * shares["total_shares"].reindex(codes)
    bp = equity / total_mv

    nm = names.reindex(codes).fillna("")
    ok = (c.notna().cumsum().loc[last] >= 60) & c.loc[last].notna() \
        & ~(nm.str.upper().str.contains("ST") | nm.str.contains("退")) \
        & (res["amt20"].loc[last] >= J["min_amount"]) & (fmv.loc[last] >= J["min_float_mv"])
    if "unlock_bad" in fund:
        ok &= ~fund["unlock_bad"].loc[last].fillna(False).astype(bool)
    if "loss_streak" in fund:
        ok &= ~(fund["loss_streak"].loc[last] >= J["loss_quarters"]).fillna(False)
    ok = ok.fillna(False).astype(bool)

    df = pd.DataFrame({"vol20": vol20, "turn20": turn20, "bp": bp})[ok]
    p = (1 - df["vol20"].rank(pct=True)) + (1 - df["turn20"].rank(pct=True)) + df["bp"].rank(pct=True)
    df["score"] = p / 3
    df = df.dropna(subset=["score"])
    df["rank"] = df["score"].rank(ascending=False, method="first").astype(int)
    df["pct"] = df["rank"] / len(df)
    df["in_pool"] = df["pct"] <= J["pool_pct"]
    df["pb"] = 1 / df["bp"].where(df["bp"] > 0)
    return df.sort_values("rank")


def signals(res: dict, pl: pd.DataFrame, cfg: dict, exclude=(), base: str | None = None) -> tuple[list[str], list[str]]:
    """今天的净水回踩信号与观察名单（按因子池排名排序）。
    观察 = 回调形态已满足（周线向上、碰 10 日线、RSI、缩量、60 日线），还没出现放量站回 5 日线。"""
    base = base or cfg["jingshui"]["base"]
    if pl.empty or f"buy_{base}" not in res:
        return [], []
    last = res[f"buy_{base}"].index[-1]
    pool_codes = pl.index[pl["in_pool"]]
    b = res[f"buy_{base}"].loc[last].reindex(pool_codes).fillna(False)
    wt = res[f"watch_{base}"].loc[last].reindex(pool_codes).fillna(False)
    ex = set(exclude)
    buy = [c for c in pool_codes if bool(b.get(c)) and c not in ex]
    watch = [c for c in pool_codes if bool(wt.get(c)) and c not in ex and c not in buy]
    return buy, watch
