"""独立思考：大盘恐慌时，买"业绩在改善、但前期跌得多"的股票。平时空仓。独立于净水回踩（直接排除它的因子池）。

时机（任一满足，当天收盘出信号）：股票池跌停 ≥ panic_min（50）家；或股票池等权 5 日累计涨跌 ≤ drop5（-5%）
      第二天开盘买 5 只，持有 10 个交易日卖出；一轮没卖完之前不再开新的一轮；不设止损止盈
  数跌停、算 5 日涨跌用的股票：非 ST、上市满 120 天、20 日均成交额 ≥ 3000 万、流通市值 ≥ 10 亿
选股池：非 ST、上市满 120 天、20 日均成交额 ≥ 3000 万、流通市值 20~500 亿、不含创业板、
        不含银行 / 煤炭 / 公用事业 / 交通运输 / 石油石化，不含净水回踩因子池
排雷：连续 ≥ 2 季扣非亏损、近 4 季净利润合计亏损（热门股排雷 hot_filter 默认关：关掉回测收益更高）
打分：扣非同比增量 ÷ 总市值（越大越好）、20 日涨幅（越小越好）、60 日涨幅（越小越好），三项百分位相加，买前 5 名

2026-12-22 换成回测收益最高的方案（scripts/best_grid.py duli），见 reports/best_grid.md
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import fundpanel, sources, store
from . import indicators as ind

CHINEXT = ("300", "301", "302")


def scan(w: dict, qfq: pd.DataFrame, fund: dict, names: pd.Series, js_pool, ind_map: pd.Series, cfg: dict,
         live: bool = True, days: int = 250) -> dict:
    """最后一个交易日的跌停家数、是否出信号、候选名单。
    返回 {ndt, need, signal, series:[[日期, 跌停家数]], rounds:[信号日], cand: DataFrame(按名次), universe, eligible}。
    live=False：财报按法定披露截止日才可用（回测口径）；True：已公布就能用。"""
    J = cfg["duli"]
    c, v = w["close"], w["volume"]
    codes = c.columns
    nm = pd.Series(names).reindex(codes).fillna("")
    not_st = ~(nm.str.upper().str.contains("ST") | nm.str.contains("退")).values
    age = c.notna().cumsum()
    tail = slice(-(days + 25), None)
    ct, vt, qt, at = c.iloc[tail], v.iloc[tail], qfq.iloc[tail], age.iloc[tail]
    fmv = fund["float_mv"].iloc[tail].ffill()
    amt = (vt * 100 * qt).rolling(20, min_periods=10).mean()
    r = ct / ind.prev_valid(ct) - 1
    lim = np.array([sources.limit_pct(x, "") for x in codes])
    dt = (r <= -lim + 0.003).values

    # ---- 恐慌：股票池跌停家数
    liquid = (at > J["min_days"]) & ct.notna() & (amt >= J["min_amount"])
    u = (liquid & (fmv >= J["count_min_float_mv"])).values & not_st[None]
    n_dt = np.r_[0, (u[:-1] & dt[1:]).sum(1)]
    ser = pd.Series(n_dt, index=ct.index).iloc[-days:]
    m5 = np.log1p(r.where(u).mean(axis=1).fillna(0)).rolling(5).sum().iloc[-days:]       # 股票池等权 5 日累计
    d5 = J.get("drop5")
    fire = (ser >= J["panic_min"]) | ((m5 <= d5) if d5 else False)
    rounds, nxt = [], -1
    for i, x in enumerate(fire.values):
        if x and i >= nxt:
            rounds.append(ser.index[i])
            nxt = i + J["hold_days"]

    # ---- 选股池（最后一天）
    last = ct.index[-1]
    fl = fmv.loc[last]
    industry = ind_map.reindex(codes).fillna("?")
    base = liquid.loc[last].values & (fl >= J["min_float_mv"]).values & not_st \
        & ~np.array([x[2:5] in CHINEXT for x in codes]) & ~codes.isin(list(js_pool))
    base = pd.Series(base, index=codes)
    rk = lambda x: x.where(base).rank(pct=True)  # noqa: E731
    rt = r.tail(30)
    vol20 = rt.rolling(20, min_periods=15).std().loc[last]
    max20 = rt.rolling(20, min_periods=15).max().loc[last]
    turn20 = (vt * 100 * qt / fmv).tail(20).mean()
    turn20 = turn20.where((vt * 100 * qt / fmv).tail(20).notna().sum() >= 10)
    zt5 = pd.Series((r.tail(5).values >= lim - 0.003).any(0), index=codes)
    dt20 = pd.Series(dt[-20:].any(0), index=codes)
    hot = zt5 | dt20
    for x in (vol20, max20, turn20):
        hot |= (rk(x) > J["hot_top"]).fillna(False)
    if not J.get("hot_filter", True):
        hot[:] = False
    blue = (fl >= J["max_float_mv"]) | industry.isin(J["exclude_industries"])
    F = c.ffill()
    d20, d60 = F.iloc[-1] / F.iloc[-21] - 1, F.iloc[-1] / F.iloc[-61] - 1
    fin = fundpanel._read("fin_q").sort_values(["code", "period"]).copy()
    fin["yoy"] = fin["dedt_q"] - fin.groupby("code")["dedt_q"].shift(4)
    fin["ttm"] = fin.groupby("code")["np_q"].rolling(4).sum().values
    if not live:
        fin = fin[fin["period"].map(fundpanel.avail_date) <= last]
    f1 = fin.dropna(subset=["yoy"]).drop_duplicates("code", keep="last").set_index("code").reindex(codes)
    tmv = qfq.ffill().iloc[-1] * store.read_meta("shares").set_index("code")["total_shares"].reindex(codes)
    imp = f1["yoy"] / tmv
    ttm = fin.dropna(subset=["ttm"]).drop_duplicates("code", keep="last").set_index("code")["ttm"].reindex(codes)
    lossy = fundpanel.lossy_now(codes, fund, J["loss_quarters"], None if live else last)
    ok = base & ~hot & ~blue & ~lossy
    score = (rk(imp).fillna(0.5) + (1 - rk(d20)).fillna(0.5) + (1 - rk(d60)).fillna(0.5)) / 3
    df = pd.DataFrame({"score": score, "imp": imp, "dedt": f1["dedt_q"], "yoy": f1["yoy"], "period": f1["period"],
                       "d20": d20, "d60": d60, "fmv": fl, "tmv": tmv, "pe": tmv / ttm, "industry": industry})[ok]
    df = df.sort_values("score", ascending=False, kind="stable").head(J["top"])
    df.insert(0, "rank", range(1, len(df) + 1))
    # 买入顺序：按名次（或先每个行业取一只再按名次补）；后面的是开盘买不进时的替补
    first = df.drop_duplicates("industry").index if J.get("spread_industry", True) else df.index
    order = list(first) + [x for x in df.index if x not in set(first)]
    n = int(ser.iloc[-1])
    return {"ndt": n, "need": J["panic_min"], "signal": bool(fire.iloc[-1]), "m5": float(np.expm1(m5.iloc[-1])), "drop5": d5, "rounds": rounds,
            "series": [[f"{d:%Y-%m-%d}", int(x)] for d, x in ser.items()], "cand": df, "order": order,
            "universe": int(base.sum()), "eligible": int(ok.sum())}
