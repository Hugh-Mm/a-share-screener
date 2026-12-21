"""技术指标。输入都是"宽表"：行 = 交易日，列 = 股票代码，停牌日为 NaN。

停牌日不参与计算：EMA 类指标用 ignore_na=True 跳过缺失行，
差分用"上一个有效收盘价"。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _ewm(x: pd.DataFrame | pd.Series, alpha: float):
    return x.ewm(alpha=alpha, adjust=False, ignore_na=True).mean()


def prev_valid(x):
    """每个位置的"上一个有效值"（跳过停牌日）。"""
    return x.ffill().shift(1)


def rsi(close, n: int = 14):
    d = close - prev_valid(close)
    up = _ewm(d.clip(lower=0), 1 / n)
    dn = _ewm((-d).clip(lower=0), 1 / n)
    r = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    r = r.where(dn != 0, 100.0)
    return r.where(close.notna())


def macd(close, fast: int = 12, slow: int = 26, sig: int = 9):
    dif = close.ewm(span=fast, adjust=False, ignore_na=True).mean() - \
        close.ewm(span=slow, adjust=False, ignore_na=True).mean()
    dif = dif.where(close.notna())
    dea = dif.ewm(span=sig, adjust=False, ignore_na=True).mean().where(close.notna())
    pd_, pe = prev_valid(dif), prev_valid(dea)
    golden = (dif > dea) & (pd_ <= pe)
    death = (dif < dea) & (pd_ >= pe)
    return dif, dea, golden, death


def atr(high, low, close, n: int = 14):
    pc = prev_valid(close)
    tr = np.fmax(np.fmax(high - low, (high - pc).abs()), (low - pc).abs())
    tr = tr.where(close.notna())
    return _ewm(tr, 1 / n).where(close.notna())


def weekly_asof(close, ma_n: int = 20, rsi_n: int = 14):
    """"截至当天"的周线指标：本周还没走完时，用当天收盘价当作本周收盘。

    这样回测里第 t 天只用到 t 天及以前的数据，不会偷看未来，和实盘一致。
    返回 (周均线, 上周的周均线, 周RSI)，形状与 close 相同。
    """
    cf = close.ffill()
    wkey = close.index.to_period("W-FRI")
    wk = cf.groupby(wkey).last()                      # 每周最后一个收盘（含本周）
    s_prev = wk.rolling(ma_n - 1, min_periods=ma_n - 1).sum().shift(1)
    ma_prevweek = wk.rolling(ma_n, min_periods=ma_n).mean().shift(1)

    dw = wk - wk.shift(1)
    ag = _ewm(dw.clip(lower=0), 1 / rsi_n).shift(1)
    al = _ewm((-dw).clip(lower=0), 1 / rsi_n).shift(1)
    wclose_prev = wk.shift(1)

    def to_daily(w):
        out = w.reindex(wkey)
        out.index = close.index
        return out

    ma = (to_daily(s_prev) + cf) / ma_n
    ch = cf - to_daily(wclose_prev)
    up = (to_daily(ag) * (rsi_n - 1) + ch.clip(lower=0)) / rsi_n
    dn = (to_daily(al) * (rsi_n - 1) + (-ch).clip(lower=0)) / rsi_n
    wr = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    wr = wr.where(dn != 0, 100.0).where(up.notna())
    m = close.notna()
    return ma.where(m), to_daily(ma_prevweek).where(m), wr.where(m)


def bull_divergence(close, r, window: int = 35, recent: int = 5, margin: float = 3):
    """底背离（近似）：最近 recent 天收盘创出比前 window 天更低的低点，
    但这段时间 RSI 的最低值比前 window 天的 RSI 最低值高出 margin 以上，且前低处于弱势区（<35）。"""
    low_recent = close.rolling(recent, min_periods=1).min()
    low_prior = close.rolling(window, min_periods=window // 2).min().shift(recent)
    r_recent = r.rolling(recent, min_periods=1).min()
    r_prior = r.rolling(window, min_periods=window // 2).min().shift(recent)
    return (low_recent < low_prior) & (r_recent > r_prior + margin) & (r_prior < 35)
