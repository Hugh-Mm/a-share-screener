"""超跌二板：2 连板后离 20 日线仍很近（之前跌得深），第二天开盘买，不涨停就卖。对 leader_ma.py 里训练期第一名的核对。

    python scripts/leader_second.py
检查：换门槛；去掉恐慌日之后的信号；按天 / 按月聚类的 t；随机对照（同一天的其他二板）；5 只小账户；和独立思考的重叠。
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
BASE = Path(os.environ.get("COMBO_CACHE", tempfile.gettempdir()))
np.seterr(all="ignore")
G = {}


def P(x, nd=2):
    return "-" if not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def acct(a):
    """小账户：slots 只，信号日收盘选、次日开盘买；第 2 天起收盘没涨停就卖，最多 15 天。"""
    key, slots, seed = a
    C, O, H, L, PC, T, LIM, zt, S, s0 = (G[k] for k in ("C", "O", "H", "L", "PC", "T", "LIM", "zt", key, "s0"))
    n = len(C)
    rng = np.random.default_rng(seed)
    kb, ks = 1.001 * 1.00025, .999 * (1 - .00075)
    cash, pos, cv, pend, legs = 1.0, {}, np.ones(n - s0), [], []
    for d in range(s0, n):
        eq = cash + sum(x[0] * C[d - 1, j] for j, x in pos.items())
        for j in pend:
            if len(pos) >= slots or j in pos or not T[d, j] or O[d, j] >= C[d - 1, j] * (1 + LIM[d, j] - .003):
                continue
            amt = min(eq / slots, cash)
            if amt < eq / slots * .5:
                break
            pos[j] = [amt / (O[d, j] * kb), O[d, j], d]
            cash -= amt
        for j in list(pos):
            sh, op, b = pos[j]
            if d == b or not T[d, j] or (zt[d, j] and d - b < 14):
                continue
            if H[d, j] <= L[d, j] * 1.0001 and C[d, j] <= PC[d, j] * (1 - LIM[d, j] + .003):
                continue
            cash += sh * C[d, j] * ks
            legs.append(C[d, j] * ks / (op * kb) - 1)
            del pos[j]
        cv[d - s0] = cash + sum(x[0] * C[d, j] for j, x in pos.items())
        q = np.flatnonzero(S[d])
        pend = list(rng.permutation(q))
    return cv, legs


def main():
    from anchor_vs_js import mix, stats
    import panic as pn
    K = pd.read_pickle(BASE / "short_cache.pkl")
    C, O, H, L, PC, T, LIM = (K[k].astype(np.float64) if K[k].dtype == np.float32 else K[k] for k in ("C", "O", "H", "L", "PC", "T", "LIM"))
    dates, n = K["dates"], len(C)
    s0, sp = (int(dates.searchsorted(pd.Timestamp(x))) for x in ("2017-01-01", "2023-01-01"))
    cy = np.array([c[2:5] in ("300", "301", "302") for c in K["codes"]])
    star = np.array([c[2:5] in ("688", "689") for c in K["codes"]])
    zt = K["zt"] & T
    lb = np.zeros(C.shape, np.int16)
    for t in range(1, n):
        lb[t] = np.where(zt[t], lb[t - 1] + 1, 0)
    ma20 = pd.DataFrame(C).rolling(20, min_periods=16).mean().values
    r20 = C / np.vstack([np.full((20, C.shape[1]), np.nan), C[:-20]]) - 1
    y20 = np.vstack([np.full((1, C.shape[1]), np.nan), r20[:-1]])
    nzt = pd.Series((zt & K["Ucnt"]).sum(1)).astype(float)
    hot = (nzt >= nzt.rolling(20, min_periods=10).mean()).values[:, None]
    base = (lb == 2) & K["Ucnt"] & ~cy[None] & ~(H <= L * 1.0001)
    base[: s0] = False
    dist = C / ma20 - 1
    can = np.zeros_like(base)
    can[:-1] = T[1:] & (O[1:] < C[:-1] * (1 + LIM[1:] - .003))
    # 每笔收益：不涨停就卖
    R = np.full(C.shape, np.nan)
    for t, j in zip(*np.nonzero(base & can)):
        for k in range(1, 25):
            d = t + 1 + k
            if d >= n:
                break
            if not T[d, j] or (H[d, j] <= L[d, j] * 1.0001 and C[d, j] <= PC[d, j] * (1 - LIM[d, j] + .003)) or (zt[d, j] and k < 14):
                continue
            R[t, j] = C[d, j] / O[t + 1, j] - 1 - .003
            break
    ev = pn.ep_dates(K["ndt"] >= 50, s0, n, 10)
    near = np.zeros(n, bool)
    for t in np.flatnonzero(K["ndt"] >= 50):
        near[t: t + 16] = True
    mon = dates.to_period("M").astype(str).values

    def show(lab, S):
        o = []
        for a, b in ((s0, sp), (sp, n)):
            t, j = np.nonzero(S[a:b] & np.isfinite(R[a:b]))
            y = R[t + a, j]
            if len(y) < 15:
                o.append(f"{len(y)}次 少")
                continue
            dy = pd.Series(y).groupby(t).mean()
            g = pd.Series(y - y.mean()).groupby(mon[t + a]).sum()
            tm = y.mean() / (np.sqrt((g ** 2).sum()) / len(y))
            o.append(f"{len(y)}次 {P(y.mean())} 胜{(y > 0).mean():.0%} 盈亏比{y[y > 0].mean() / -y[y <= 0].mean():.2f} t(按月){tm:.1f} 按天{P(dy.mean())}（{len(dy)}天）")
        print(f"{lab} | " + " / ".join(o))
    M = base & (dist <= .12)
    print("一、不同门槛（训练 / 验证）")
    show("全部二板", base)
    for x in (.05, .08, .10, .12, .14, .16, .20, .25):
        show(f"离 20 日线 ≤{x:.0%}", base & (dist <= x))
    show("离 20 日线 >25%", base & (dist > .25))
    print("\n二、加一个条件")
    show("≤12% + 前 20 日涨 <10%（训练第一名）", M & (y20 < .10))
    show("≤12% + 涨停家数高于 20 日均", M & hot)
    show("≤12% + 不连亏且盈利", M & ~K["lossy"])
    show("≤12% 不含科创板", M & ~star[None])
    show("≤12% 近 20 天跌停过的除外", M & ~pd.DataFrame(K["dt"]).rolling(20, min_periods=1).max().values.astype(bool))
    print("\n三、是不是又是恐慌反弹？")
    show("恐慌日之后 15 天内", M & near[:, None])
    show("其他时间", M & ~near[:, None])
    show("对照：恐慌后 15 天内的其他二板", base & (dist > .12) & near[:, None])
    t, j = np.nonzero(M & np.isfinite(R))
    yy = pd.Series(R[t, j])
    g = yy.groupby(dates[t].year)
    print("每年：", {int(k): f"{len(v)}次 {P(v.mean(), 1)}" for k, v in g})
    top = yy.groupby(t).agg(["size", "mean"]).sort_values("size", ascending=False).head(8)
    print("信号最多的几天：", {f"{dates[k]:%Y-%m-%d}": f"{int(a)}只 {P(b, 1)}" for k, (a, b) in top.iterrows()})
    print("去掉这 8 天：", P(yy[~pd.Series(t).isin(top.index)].mean()), " 去掉最好的 5%：", P(np.sort(yy)[: int(len(yy) * .95)].mean()))
    # 同一天的其他二板
    d = []
    for a in np.unique(t):
        q = np.flatnonzero(base[a] & ~M[a] & np.isfinite(R[a]))
        if len(q):
            d.append((a, R[a, M[a] & np.isfinite(R[a])].mean() - R[a, q].mean()))
    d = np.array(d)
    for lab, w in (("训练", d[:, 0] < sp), ("验证", d[:, 0] >= sp)):
        x = d[w, 1]
        print(f"{lab}：比同一天的其他二板多赚 {P(x.mean())}（t={x.mean() / x.std(ddof=1) * len(x) ** .5:.1f}，{len(x)} 天）")
    print("\n四、小账户（随机挑 60 次中位）")
    G.update(C=C, O=O, H=H, L=L, PC=PC, T=T, LIM=LIM, zt=zt, s0=s0, all=base, m12=M, m10=base & (dist <= .10), m15=base & (dist <= .15), m12h=M & hot, m12p=M & ~K["lossy"], m12n=M & ~near[:, None])
    sd = dates[s0:]
    keep = None
    with mp.get_context("fork").Pool(4) as p:
        for lab, k, sl in (("全部二板 5 只", "all", 5), ("≤12% 5 只", "m12", 5), ("≤12% 3 只", "m12", 3), ("≤12% 10 只", "m12", 10), ("≤10% 5 只", "m10", 5), ("≤15% 5 只", "m15", 5),
                           ("≤12% + 市场热 5 只", "m12h", 5), ("≤12% + 盈利 5 只", "m12p", 5), ("≤12% 去掉恐慌后 15 天 5 只", "m12n", 5)):
            rs = p.map(acct, [(k, sl, i) for i in range(60)], chunksize=5)
            es = [pd.Series(x[0], index=sd) for x in rs]
            q = pd.DataFrame([stats(e) for e in es])
            keep = es if k == "m12" and sl == 5 else keep
            print(f"{lab} | 训{P(q.train.median(), 1)} 验{P(q.valid.median(), 1)} 全{P(q.cagr.median(), 1)}（差运气 {P(q.cagr.quantile(.1), 1)}） 回撤{P(q.mdd.median(), 1)} 夏普{q.sharpe.median():.2f} 每年{np.mean([len(x[1]) for x in rs]) / 10:.0f}笔")
    e = keep[0].pct_change()
    a = np.isin(np.arange(n), [t + k for t in ev for k in range(1, 11)])[s0:]
    print(f"账户收益里，来自独立思考持仓期（恐慌后 10 天）的占 {np.log1p(e[a]).sum() / np.log1p(e).sum():.0%}")


if __name__ == "__main__":
    main()
