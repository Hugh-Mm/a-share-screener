"""选股规则。实盘（scripts/run.py）和回测（scripts/backtest.py）共用这一份逻辑。

筛选顺序：
  0. 大盘环境：沪深300 在 20 周均线上方
  1. 过滤：非 ST、上市满 60 天、20 日均成交额 ≥ 5000 万、当天未涨停、当天有成交
  2. 周线趋势：收盘 > 20 周均线，且 20 周均线向上
  3. 日线买点：最近 5 天 RSI<30 或出现底背离；当天 MACD 金叉；当天放量（> 前 5 日均量 1.5 倍）
  4. 旧加分：跑赢沪深300（20 日）、所在行业强势、底背离。检验下来方向是反的，只给以前的回测脚本复现用；网页的总分见 score.py
"""
from __future__ import annotations

import pandas as pd

from . import indicators as ind
from .sources import limit_pct

FIELDS = ["open", "high", "low", "close", "volume"]


def to_wide(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    for f in FIELDS:
        out[f] = df.pivot(index="date", columns="code", values=f).sort_index()
    return out


def market_state(idx_close: pd.Series, ma_n: int = 20) -> pd.DataFrame:
    frame = idx_close.to_frame("idx")
    ma, _, _ = ind.weekly_asof(frame, ma_n=ma_n)
    return pd.DataFrame({"close": idx_close, "ma_w": ma["idx"], "ok": idx_close > ma["idx"]})


def rs_rank(close: pd.DataFrame, days: int = 120) -> pd.DataFrame:
    """全市场相对强度：过去 days 天涨幅的横截面百分位（0~1）。"""
    cf = close.ffill()
    ret = cf / cf.shift(days) - 1
    return ret.where(close.notna()).rank(axis=1, pct=True)


def industry_rank(ret20: pd.DataFrame, industry: pd.Series) -> pd.DataFrame:
    """每天各行业 20 日涨幅中位数的百分位排名，映射回个股（0~1，越大越强）。"""
    ind_map = industry.reindex(ret20.columns)
    valid = ind_map.dropna()
    if valid.empty:
        return pd.DataFrame(index=ret20.index, columns=ret20.columns, dtype=float)
    med = ret20[valid.index].T.groupby(valid.values).median().T     # 日期 × 行业
    rank = med.rank(axis=1, pct=True)
    out = rank.reindex(columns=ind_map.values)
    out.columns = ret20.columns
    return out


def compute(w: dict[str, pd.DataFrame], *, names: pd.Series, factor: pd.Series,
            idx_close: pd.Series, cfg: dict, ind_rank: pd.DataFrame | None = None,
            rs_rank: pd.DataFrame | None = None, fund: dict | None = None) -> dict:
    """fund：fundpanel.build() 的结果（可选）；rs_rank：全市场相对强度百分位（可选）。"""
    c, h, l, v = w["close"], w["high"], w["low"], w["volume"]
    codes = c.columns
    dc, wc, fc, xc = cfg["daily"], cfg["weekly"], cfg["filters"], cfg["exit"]

    r = ind.rsi(c, dc["rsi_n"])
    dif, dea, golden, death = ind.macd(c, *dc["macd"])
    atr = ind.atr(h, l, c, xc["atr_n"])
    ma_w, ma_w_prev, wrsi = ind.weekly_asof(c, wc["ma"], wc["rsi_n"])
    div = ind.bull_divergence(c, r, dc["div_window"], dc["lookback"], dc["div_rsi_margin"])

    # ---- 过滤
    names = names.reindex(codes).fillna("")
    fac = factor.reindex(codes)
    is_st = names.str.upper().str.contains("ST") | names.str.contains("退")
    lim = pd.Series([limit_pct(code, nm) for code, nm in zip(codes, names)], index=codes)
    pc = ind.prev_valid(c)
    limit_up = c >= pc * (1 + lim - 0.003)
    bars = c.notna().cumsum()
    amount = v * 100 * c / fac            # 近似成交额（元）：成交量(手)×100×前复权价
    amt20 = amount.rolling(20, min_periods=10).mean()

    filt = (bars >= fc["min_bars"]) & (amt20 >= fc["min_amount"]) & (v > 0)
    if fc.get("exclude_st", True):
        filt = filt & ~is_st.values          # 按列广播：ST 股整列为 False
    if fc.get("skip_limit_up", True):
        filt &= ~limit_up
    base_filt = filt.copy()                 # 基础过滤（不含基本面），扭亏名单用

    # ---- 基本面排雷
    fcfg = cfg.get("fundamental", {})
    fund = fund or {}

    def fz(k):
        x = fund.get(k)
        return x.reindex(index=c.index, columns=codes).fillna(False).astype(bool) if x is not None else None
    for flag, key in [("loss_filter", "loss"), ("goodwill_filter", "goodwill_bad"),
                      ("mcap_filter", "small_cap"), ("unlock_filter", "unlock_bad")]:
        x = fz(key)
        if fcfg.get(flag) and x is not None:
            filt &= ~x

    # ---- 相对强度
    sc = cfg.get("strength", {})
    if rs_rank is not None:
        rs_rank = rs_rank.reindex(index=c.index, columns=codes)
        if sc.get("rs_rank_min", 0) > 0:
            filt &= rs_rank >= sc["rs_rank_min"]

    # ---- 周线趋势
    trend = (c > ma_w) & (ma_w > ma_w_prev)

    # ---- 日线买点
    oversold = r.rolling(dc["lookback"], min_periods=1).min() < dc["oversold"]
    div_recent = div.astype(float).rolling(dc["lookback"], min_periods=1).max() > 0
    rsi_setup = oversold | div_recent
    # 回踩均线 + 缩量
    touch = None
    for n in dc.get("pullback_ma", [20, 60]):
        ma = c.rolling(n, min_periods=n).mean()
        t = (l / ma).rolling(dc["lookback"], min_periods=1).min() <= 1 + dc.get("pullback_tol", 0.01)
        touch = t if touch is None else (touch | t)
    ma60 = c.rolling(60, min_periods=60).mean()
    shrink = (v.rolling(5, min_periods=3).mean() / v.rolling(20, min_periods=10).mean()).shift(1) \
        < dc.get("shrink_ratio", 0.8)
    pullback = touch & shrink & (c > ma60 * 0.98)
    mode = dc.get("setup", "rsi")
    setup = rsi_setup if mode == "rsi" else pullback if mode == "pullback" else (rsi_setup | pullback)
    vol_ma = v.rolling(dc["vol_ma"], min_periods=3).mean().shift(1)
    vol_ok = v > vol_ma * dc["vol_ratio"]
    trigger = golden & vol_ok

    buy = filt & trend & setup & trigger
    watch = filt & trend & setup & ~trigger

    # ---- 旧加分（只给以前的回测脚本复现用，网页不再显示）
    cf = c.ffill()
    ret20 = cf / cf.shift(20) - 1
    idx = idx_close.reindex(c.index).ffill()
    idx_ret20 = idx / idx.shift(20) - 1
    rs_ok = ret20.gt(idx_ret20, axis=0)
    if ind_rank is None:
        ind_rank = pd.DataFrame(index=c.index, columns=codes, dtype=float)
    ind_rank = ind_rank.reindex(index=c.index, columns=codes)
    ind_strong = ind_rank >= cfg["score"]["industry_top_pct"]
    score = rs_ok.astype(int) + ind_strong.astype(int) + div_recent.astype(int)

    # ================================================================ 三套选股标准
    S = cfg.get("strategies", {})
    o = w["open"]
    lb = dc["lookback"]
    pc_ = ind.prev_valid(c)
    ph = ind.prev_valid(h)
    vratio = v / vol_ma
    rsi_min5 = r.rolling(lb, min_periods=1).min()
    ma5 = c.rolling(5, min_periods=5).mean()
    sig = {}

    # A 低波回调：周线向上；回踩均线 + RSI 回到中位 + 缩量；放量收复昨日高点和 5 日线
    for ka in [k for k in S if k == "A" or S[k].get("type") == "pullback"]:
        a = S[ka]
        maA = c.rolling(a["touch_ma"], min_periods=a["touch_ma"]).mean()
        touchA = (l / maA).rolling(lb, min_periods=1).min() <= 1 + a["touch_tol"]
        shrinkA = (v.rolling(5, min_periods=3).mean() / v.rolling(20, min_periods=10).mean()).shift(1) < a["shrink_ratio"]
        setupA = touchA & (rsi_min5 >= a["rsi_low"]) & (rsi_min5 <= a["rsi_high"]) & shrinkA
        floor = a.get("ma60_floor", 0.98)              # 昨收在 60 日线 × floor 上方；0 = 不要求
        if floor:
            setupA &= pc_ > ind.prev_valid(ma60) * floor
        trigA = (c > ph) & (c > ma5) & (vratio > a["vol_ratio"])
        if a.get("reclaim_ma5"):                       # 重新站上 5 日线：昨天收盘不在 5 日线上方
            trigA &= pc_ <= ind.prev_valid(ma5)
        sig[ka] = (filt & trend & setupA & trigA, filt & trend & setupA & ~trigA)

    # B：长期均线不向下；近期超卖或底背离；MACD 柱零轴下拐头 + 收阳收涨（skip 里的条件不用）
    b = S.get("B")
    if b:
        mal = c.rolling(b["ma_long"], min_periods=int(b["ma_long"] * 0.8)).mean()
        regimeB = mal >= mal.shift(20)
        offB = b.get("skip") or []
        setupB = regimeB | True if "oversold" in offB else (rsi_min5 < b["oversold"]) | div_recent
        hist = dif - dea
        h1, h2 = ind.prev_valid(hist), ind.prev_valid(hist).shift(1)
        trigB = (hist < 0) & (c > o) & (c > pc_)
        if "macd_turn" not in offB:
            trigB &= (hist > h1) & (h1 <= h2)
        sig["B"] = (filt & regimeB & setupB & trigB, filt & regimeB & setupB & ~trigB)

    # C：周线向上；前 N 日窄幅整理；放量（突破箱体上沿），RSI 不过热（skip 里的条件不用）
    cc = S.get("C")
    if cc:
        n = cc["box_days"]
        box_hi = h.rolling(n, min_periods=n).max().shift(1)
        box_lo = l.rolling(n, min_periods=n).min().shift(1)
        setupC = (box_hi - box_lo) / pc_ <= cc["box_max_range"]
        trigC = (vratio > cc["vol_ratio"]) & (r >= cc["rsi_min"]) & (r <= cc["rsi_max"])
        if "breakout" not in (cc.get("skip") or []):
            trigC &= c > box_hi
        nearC = c >= box_hi * 0.97          # 观察：离箱体上沿 3% 以内
        sig["C"] = (filt & trend & setupC & trigC, filt & trend & setupC & ~trigC & nearC)

    extra = {}
    for k, (bb, ww) in sig.items():
        extra[f"buy_{k}"], extra[f"watch_{k}"] = bb, ww

    turnaround = fz("turnaround")
    turn_list = (base_filt & turnaround) if turnaround is not None else None

    return dict(**extra, pullback=pullback, rs_rank=rs_rank, turnaround=turn_list, base_filt=base_filt, rsi=r, wrsi=wrsi, dif=dif, dea=dea, golden=golden, death=death, atr=atr,
                ma_w=ma_w, ma_w_prev=ma_w_prev, trend=trend, oversold=oversold, div=div_recent,
                setup=setup, vol_ok=vol_ok, vol_ma=vol_ma, trigger=trigger, filt=filt, limit_up=limit_up,
                buy=buy, watch=watch, ret20=ret20, rs_ok=rs_ok, ind_rank=ind_rank,
                ind_strong=ind_strong, score=score, amt20=amt20)
