"""把基本面数据按"当时能看到什么"对齐成宽表（行 = 交易日，列 = 股票）。

回测（live=False）：某个报告期的数据从法定截止日（avail_date）起才能用，绝不提前。
实盘（live=True）：已经公布的数据马上就用（同花顺上有就是已公布）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import store
from .fundamentals import avail_date

FUND = store.DATA / "fundamentals"


def _read(name: str) -> pd.DataFrame:
    p = FUND / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def quarter_features(fin: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """每个 (股票, 报告期) 算出：连续亏损季数、是否扭亏、商誉/净资产。"""
    fc = cfg["fundamental"]
    fin = fin.sort_values(["code", "period"]).copy()
    neg = (fin["dedt_q"] < 0).astype(float).where(fin["dedt_q"].notna())

    # 连续亏损季数（截至本季）
    def streak(s):
        out, n = [], 0
        for x in s:
            n = n + 1 if x == 1 else 0
            out.append(n)
        return pd.Series(out, index=s.index)
    fin["loss_streak"] = neg.groupby(fin["code"]).transform(streak)
    fin["loss_filter"] = fin["loss_streak"] >= fc["loss_quarters"]

    # 扭亏：本季扣非 > 0，此前连续 ≥ N 季 < 0，同比改善，营收同比增长
    prev_streak = fin.groupby("code")["loss_streak"].shift(1)
    d4 = fin.groupby("code")["dedt_q"].shift(4)
    r4 = fin.groupby("code")["rev_q"].shift(4)
    turn = (fin["dedt_q"] > 0) & (prev_streak >= fc["turnaround_prior_losses"]) & (fin["dedt_q"] > d4.fillna(-np.inf))
    if fc.get("turnaround_need_revenue_growth", True):
        turn &= fin["rev_q"] > r4
    fin["turnaround"] = turn

    gw = fin["goodwill"].fillna(0)
    eq = fin["equity"]
    fin["gw_ratio"] = (gw / eq).where(eq > 0, np.where(gw > 0, np.inf, 0.0))
    fin["avail"] = fin["period"].map(avail_date)
    return fin


def _asof_wide(df: pd.DataFrame, col: str, dates: pd.DatetimeIndex, codes, when: str = "avail") -> pd.DataFrame:
    """把 (code, when, col) 做成宽表：每个交易日取 when ≤ 当天 的最新值。"""
    x = df[["code", when, col]].dropna(subset=[when]).copy()
    x[when] = pd.to_datetime(x[when]).astype(dates.dtype)     # 统一日期精度
    x = x.sort_values(when, kind="stable")      # 年报和一季报同一天到期：保持原来按报告期的顺序，取较新的一季
    x = x.drop_duplicates(["code", when], keep="last")
    wide = x.pivot(index=when, columns="code", values=col)
    allidx = wide.index.union(dates)
    wide = wide.reindex(allidx).ffill().reindex(dates)
    return wide.reindex(columns=codes)


def lossy_now(codes, fund: dict, quarters: int, last=None) -> pd.Series:
    """最后一天：连续 ≥ quarters 季扣非亏损，或近 4 季净利润合计 ≤ 0。last 给定时只用该日之前按法定截止日能看到的财报（回测口径）。"""
    fin = _read("fin_q").sort_values(["code", "period"]).copy()
    fin["ttm"] = fin.groupby("code")["np_q"].rolling(4).sum().values
    if last is not None:
        fin = fin[fin["period"].map(avail_date) <= last]
    ttm = fin.dropna(subset=["ttm"]).drop_duplicates("code", keep="last").set_index("code")["ttm"].reindex(codes)
    return (fund["loss_streak"].iloc[-1].reindex(codes) >= quarters) | ~(ttm > 0)


def float_mv(qfq: pd.DataFrame, fs_now: pd.Series | None = None) -> pd.DataFrame:
    """当时的流通市值 = 真实股价 × 当时的流通股本（data/meta/shares_hist）。没有历史的股票用现在的股本 × 前复权价近似。"""
    codes = qfq.columns
    if fs_now is None:
        fs_now = store.read_meta("shares").set_index("code")["float_shares"]
    fs_now = fs_now.reindex(codes)
    f, h = store.hist_wide("factor", qfq.index, codes), store.hist_wide("fshares", qfq.index, codes)
    k = (h * store.read_meta("factors").set_index("code")["factor"].reindex(codes) / f)
    return qfq * k.where(k > 0).fillna(fs_now)


def build(dates: pd.DatetimeIndex, codes, close_qfq: pd.DataFrame | None, cfg: dict, live: bool = False) -> dict:
    """返回宽表 dict：loss(要剔除)、turnaround(扭亏名单)、goodwill_bad、small_cap、unlock_bad、
    以及展示用的 loss_streak、gw_ratio、last_dedt。缺数据时对应项为 False / NaN。"""
    fc = cfg["fundamental"]
    out = {}
    dates = pd.DatetimeIndex(dates)
    fin = _read("fin_q")
    empty_b = pd.DataFrame(False, index=dates, columns=codes)
    if fin.empty:
        for k in ["loss", "turnaround", "goodwill_bad", "unlock_bad", "small_cap"]:
            out[k] = empty_b
        return out
    q = quarter_features(fin, cfg)
    if live:
        q["avail"] = q["avail"].where(q["avail"] <= dates[-1], dates[-1])   # 已公布就能用
    q["turn_until"] = q["period"].map(avail_date) + pd.Timedelta(days=fc["turnaround_days"])

    # 用"有扣非数据"的报告期，按可用日对齐
    qq = q.dropna(subset=["dedt_q"])
    out["loss_streak"] = _asof_wide(qq, "loss_streak", dates, codes)
    out["loss"] = (out["loss_streak"] >= fc["loss_quarters"]).fillna(False)
    out["last_dedt"] = _asof_wide(qq, "dedt_q", dates, codes)
    turn = _asof_wide(qq.assign(turnaround=qq["turnaround"].astype(float)), "turnaround", dates, codes)
    tu = pd.to_datetime(qq["turn_until"]).values.astype("datetime64[ns]").astype("int64")
    until = _asof_wide(qq.assign(tu=tu), "tu", dates, codes)
    di = dates.values.astype("datetime64[ns]").astype("int64")
    dates_i = pd.DataFrame(np.repeat(di[:, None], len(codes), axis=1), index=dates, columns=codes)
    out["turnaround"] = (turn == 1) & (dates_i <= until)

    # 商誉：每年 1–4 月（年报减值季）排除 商誉/净资产 > 阈值
    gw = _asof_wide(q.dropna(subset=["equity"]), "gw_ratio", dates, codes)
    out["gw_ratio"] = gw
    season = pd.Series(dates.month.isin(fc["goodwill_months"]), index=dates)
    out["goodwill_bad"] = (gw > fc["goodwill_max"]).fillna(False) & season.values[:, None]

    # 流通市值下限（回测用"当前流通股本 × 前复权价"近似）
    sh = store.read_meta("shares")
    if close_qfq is not None and not sh.empty:
        fs = sh.set_index("code")["float_shares"].reindex(codes)
        mv = float_mv(close_qfq.reindex(index=dates, columns=codes), fs)
        out["float_mv"] = mv
        out["small_cap"] = (mv < fc["min_float_mv"]).fillna(False)
    else:
        out["small_cap"] = empty_b

    # 解禁：未来 N 天累计解禁股数 / 流通股本 ≥ 阈值
    ul = _read("unlock")
    out["unlock_bad"] = empty_b.copy()
    if not ul.empty and not sh.empty:
        fs = sh.set_index("code")["float_shares"]
        ul = ul[ul["code"].isin(set(codes))]
        horizon = pd.Timedelta(days=fc["unlock_days"])
        pos = {c: i for i, c in enumerate(codes)}
        arr = np.zeros((len(dates), len(codes)))
        dv = dates.values
        # 占流通股本的比例。实盘用现在的股本；回测要用当时的，否则后来股本变大的公司，历史上的比例会被算小
        fs_then = np.broadcast_to(fs.reindex(codes).values, arr.shape) if live else store.hist_wide("fshares", dates, codes).fillna(fs.reindex(codes)).values
        for r in ul.itertuples(index=False):
            # 从 max(公告日, 解禁日-horizon) 到解禁日前一天，这笔解禁算"即将解禁"
            start = r.date - horizon
            if pd.notna(r.ann_date) and r.ann_date > start:
                start = r.ann_date
            i0, i1, j = np.searchsorted(dv, np.datetime64(start)), np.searchsorted(dv, np.datetime64(r.date)), pos[r.code]
            if i1 > i0 and fs_then[i0, j] > 0:
                arr[i0:i1, j] += r.shares / fs_then[i0, j]
        out["unlock_ratio"] = pd.DataFrame(arr, index=dates, columns=codes)
        out["unlock_bad"] = out["unlock_ratio"] >= fc["unlock_max_ratio"]
    return out


def live_extras(codes, cfg: dict) -> dict:
    """只在实盘用的：大股东质押比例、股东户数是否连续减少、业绩预告扭亏。"""
    fc = cfg["fundamental"]
    res = {"pledge": pd.Series(dtype=float), "holders_down": pd.Series(dtype=bool),
           "forecast_turn": pd.DataFrame()}
    pl = _read("pledge")
    if not pl.empty:
        res["pledge"] = pl.set_index("code")["pledge"].reindex(codes)
    h = _read("holders")
    if not h.empty:
        h = h.sort_values(["code", "date"])
        last3 = h.groupby("code").tail(3)

        def down(s):
            v = s.values
            return len(v) >= 3 and v[-1] < v[-2] < v[-3]
        res["holders_down"] = last3.groupby("code")["holders"].apply(down).reindex(codes).fillna(False)
        res["holders_chg"] = h.groupby("code")["holders"].apply(
            lambda s: s.iloc[-1] / s.iloc[-2] - 1 if len(s) >= 2 and s.iloc[-2] else np.nan).reindex(codes)
    f = _read("forecast")
    fin = _read("fin_q")
    if not f.empty and not fin.empty:
        today = pd.Timestamp.now().normalize()
        f = f[f["ann_date"] >= today - pd.Timedelta(days=fc["turnaround_days"])].copy()
        # 去年同期累计净利润（单季相加）
        fin = fin.copy()
        fin["year"] = fin["period"].dt.year
        fin = fin.sort_values(["code", "period"])
        fin["np_cum"] = fin.groupby(["code", "year"])["np_q"].cumsum()
        last_year = fin.set_index(["code", "period"])["np_cum"]
        rows = []
        for r in f.itertuples(index=False):
            ly = r.period - pd.DateOffset(years=1) + pd.offsets.MonthEnd(0)
            prev = last_year.get((r.code, ly), np.nan)
            if r.np_low > 0 and (prev < 0 or "扭亏" in str(r.text)):
                rows.append({"code": r.code, "ann_date": r.ann_date, "period": r.period, "np_low": r.np_low,
                             "np_high": r.np_high, "prev": prev})
        res["forecast_turn"] = pd.DataFrame(rows)
    return res


def latest_info(cfg: dict) -> pd.DataFrame:
    """每只股票最新一个已公布季度的情况（实盘展示用）：
    period, dedt_q, dedt_yoy（同比变化，元）, rev_yoy（营收同比）, loss_streak, prior_losses, gw_ratio, turnaround。"""
    fin = _read("fin_q")
    if fin.empty:
        return pd.DataFrame()
    q = quarter_features(fin, cfg).dropna(subset=["dedt_q"])
    q["prior_losses"] = q.groupby("code")["loss_streak"].shift(1)
    q["dedt_yoy"] = q["dedt_q"] - q.groupby("code")["dedt_q"].shift(4)
    r4 = q.groupby("code")["rev_q"].shift(4)
    q["rev_yoy"] = (q["rev_q"] / r4 - 1).where(r4 > 0)
    last = q.sort_values("period").groupby("code").tail(1).set_index("code")
    return last[["period", "dedt_q", "dedt_yoy", "rev_yoy", "loss_streak", "prior_losses", "gw_ratio", "turnaround"]]


def pe_inputs(dates, codes, cfg: dict, live: bool = False) -> dict:
    """PE(TTM) 需要的：近 4 季归母净利润合计（np_ttm）、最新一季扣非同比变化（dedt_yoy），按可用日对齐成宽表。"""
    fin = _read("fin_q")
    if fin.empty:
        e = pd.DataFrame(index=dates, columns=codes, dtype=float)
        return {"np_ttm": e, "dedt_yoy": e}
    dates = pd.DatetimeIndex(dates)
    q = fin.sort_values(["code", "period"]).dropna(subset=["np_q"]).copy()
    g = q.groupby("code")
    q["np_ttm"] = g["np_q"].transform(lambda s: s.rolling(4, min_periods=4).sum())
    # 4 个季度必须连续（中间缺季度就不算）
    q["span"] = g["period"].transform(lambda s: (s - s.shift(3)).dt.days)
    q.loc[q["span"] > 300, "np_ttm"] = np.nan
    q["dedt_yoy"] = q["dedt_q"] - g["dedt_q"].shift(4)
    q["avail"] = q["period"].map(avail_date)
    if live:
        q["avail"] = q["avail"].where(q["avail"] <= dates[-1], dates[-1])
    return {"np_ttm": _asof_wide(q, "np_ttm", dates, codes), "dedt_yoy": _asof_wide(q, "dedt_yoy", dates, codes)}
