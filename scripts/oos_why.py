"""样本外为什么差：把每笔收益拆成"同期全市场平均涨跌"和"选股多赚的"。

    python scripts/oos_why.py old|full
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import backtest as bt
import backtest_main as bm
import oos_test

CO = ["周线", "碰10", "RSI", "缩量", "过昨高", "站回5", "量比"]
P = lambda x: f"{x * 100:+.2f}%"  # noqa: E731


def main(kind):
    oos_test.patch(kind)
    kp, orig = {}, bm.block

    def cap(key, name, res, d, t=None, **kw):
        kp[key] = t
        return orig(key, name, res, d, t, **kw)
    bm.block = cap
    d = bm.part1()[0]
    bm.G.clear()
    bm.part2(d)
    S = pd.read_pickle(bm.BASE / "short_cache.pkl")
    dates, mk = S["dates"], np.nan_to_num(S["mk"])
    cum = np.cumprod(1 + mk)
    n = len(dates)
    for key, name in (("JS", "静水回踩（全部信号）"), ("DL", "独立思考")):
        t = kp[key].copy()
        i = dates.get_indexer(pd.DatetimeIndex(t["signal"]))
        e = np.minimum(i + t["hold"].astype(int).values, n - 1)
        t["mk"] = cum[e] / cum[i] - 1
        t["ex"] = t["ret"] - t["mk"]
        g = t.groupby("signal")[["ret", "mk", "ex"]].mean()
        se = g["ex"].std() / np.sqrt(len(g))
        print(f"{name}：{len(t)} 笔 {len(g)} 个信号日；按信号日平均每笔 {P(g.ret.mean())} = 同期全市场 {P(g.mk.mean())} + 选股多赚 {P(g.ex.mean())}（标准误 {se * 100:.2f}）")
        y = t.assign(y=pd.to_datetime(t["signal"]).dt.year).groupby("y")[["ret", "mk", "ex"]].mean() * 100
        print(y.round(1).T.to_string())
    # 因子本身：低换手 / 静水因子池 / 恐慌打分 相对全市场
    K = pd.read_pickle(bm.BASE / "best.pkl")
    D = K["D"]
    s0 = D["start_i"]
    O, C = D["O"], D["C"]
    r = np.vstack([np.full((1, C.shape[1]), np.nan), C[1:] / C[:-1] - 1])
    pv = lambda u: np.vstack([np.zeros((1, u.shape[1]), bool), u[:-1]])  # noqa: E731
    ann = lambda x: np.nanprod(1 + x) ** (244 / len(x)) - 1  # noqa: E731
    U = K["univ"]
    tr = np.where(U & ~K["lossy"], K["turn"][120], np.nan)
    rk = pd.DataFrame(tr).rank(axis=1, pct=True).values
    N = pd.DataFrame(tr).rank(axis=1).values
    for nm, u in (("全市场等权", U), ("不亏损的等权", U & ~K["lossy"]), ("静水因子池（前 10%）", U & (K["rp"] <= .10)), ("换手最低 10%", rk <= .10), ("换手最低 30 只", N <= 30), ("换手最低 9 只", N <= 9)):
        x = np.nanmean(np.where(pv(u)[s0:], r[s0:], np.nan), axis=1)
        print(f"{nm}：每天等权、不算成本，年化 {ann(x) * 100:+.1f}%")


if __name__ == "__main__":
    main(sys.argv[1])
