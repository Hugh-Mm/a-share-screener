"""龙头：首板 / 二板后买入，加均线、放量、突破、形态、情绪条件的排列组合。

    python scripts/leader_ma.py
信号日收盘确认涨停（不含一字板），第二天开盘买（开盘涨停买不到）；条件只用信号日收盘和第二天开盘价。
卖法：第 2 / 3 / 5 / 10 天收盘；止损 5% 止盈 10%；"不涨停就卖"（从第 2 天起，收盘没涨停就卖，最多 15 天）。一字跌停卖不出就顺延。
成本 0.3%。训练期 2017–2022 挑选，验证期 2023 至今核对。需要 short_factors.py prep 的缓存（COMBO_CACHE）。
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
BASE = Path(os.environ.get("COMBO_CACHE", tempfile.gettempdir()))
np.seterr(all="ignore")
COST = .003
MINN = 200


def P(x, nd=2):
    return "-" if not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def main():
    t0 = time.time()
    K = pd.read_pickle(BASE / "short_cache.pkl")
    C, O, H, L, PC, T, LIM, V = (K[k].astype(np.float64) if K[k].dtype == np.float32 else K[k] for k in ("C", "O", "H", "L", "PC", "T", "LIM", "V"))
    dates, n = K["dates"], len(C)
    s0, sp = (int(dates.searchsorted(pd.Timestamp(x))) for x in ("2017-01-01", "2023-01-01"))
    cy = np.array([c[2:5] in ("300", "301", "302") for c in K["codes"]])
    U, zt = K["Ucnt"] & ~cy[None], K["zt"] & T
    lb = np.zeros(C.shape, np.int16)
    for t in range(1, n):
        lb[t] = np.where(zt[t], lb[t - 1] + 1, 0)
    Cd, Vd, Hd, Ld = pd.DataFrame(C), pd.DataFrame(np.where(T, V, np.nan)), pd.DataFrame(H), pd.DataFrame(L)
    ma = {k: Cd.rolling(k, min_periods=int(k * .8)).mean().values for k in (5, 10, 20, 60, 120, 250)}
    hi = {k: Hd.shift(1).rolling(k, min_periods=int(k * .6)).max().values for k in (20, 60, 250)}
    lo20 = Ld.shift(1).rolling(20, min_periods=12).min().values
    v = {k: Vd.shift(1).rolling(k, min_periods=3).mean().values for k in (5, 20, 60)}
    e12, e26 = Cd.ewm(span=12, adjust=False).mean(), Cd.ewm(span=26, adjust=False).mean()
    dif = (e12 - e26).values
    dea = pd.DataFrame(dif).ewm(span=9, adjust=False).mean().values
    y1 = lambda x, k=1: np.vstack([np.full((k, x.shape[1]), np.nan), x[:-k].astype(float)])  # noqa: E731
    turn5 = K["fx"]["5日换手"]
    r20 = C / y1(C, 20) - 1
    nzt = pd.Series((zt & K["Ucnt"]).sum(1)).astype(float)
    hot = (nzt >= nzt.rolling(20, min_periods=10).mean()).values
    top = lb.max(1)
    ind = pd.factorize(K["ind"])[0]
    izt = np.zeros(C.shape, np.float32)
    for g in range(ind.max() + 1):
        izt[:, ind == g] = (zt & K["Ucnt"])[:, ind == g].sum(1)[:, None]
    m1 = {k: y1(x) for k, x in ma.items()}                    # 涨停前一天的均线
    c1 = y1(C)
    M = {
        "均线：涨停前多头排列(5>10>20>60)": (m1[5] > m1[10]) & (m1[10] > m1[20]) & (m1[20] > m1[60]),
        "均线：涨停前空头排列(5<10<20<60)": (m1[5] < m1[10]) & (m1[10] < m1[20]) & (m1[20] < m1[60]),
        "均线：涨停前5/10/20粘合(差≤3%)": (np.maximum.reduce([m1[5], m1[10], m1[20]]) / np.minimum.reduce([m1[5], m1[10], m1[20]]) <= 1.03),
        "均线：涨停当天站上60日线": (C > ma[60]) & (c1 <= m1[60]), "均线：涨停当天站上年线": (C > ma[250]) & (c1 <= m1[250]),
        "均线：在年线上方": C > ma[250], "均线：在年线下方": C < ma[250], "均线：20日线向上": ma[20] > y1(ma[20], 5), "均线：60日线向上": ma[60] > y1(ma[60], 10),
        "均线：离20日线≤12%": C / ma[20] <= 1.12, "MACD：涨停当天金叉": (dif > dea) & (y1(dif) <= y1(dea)), "MACD：零轴上方": dif > 0,
        "突破：创20日新高": C > hi[20], "突破：创60日新高": C > hi[60], "突破：创250日新高": C > hi[250], "形态：前20日横盘(振幅≤15%)": hi[20] / lo20 <= 1.15,
        "量：放量≥2倍(比5日)": V >= 2 * v[5], "量：放量≥3倍(比5日)": V >= 3 * v[5], "量：缩量板(≤5日均量)": V <= v[5], "量：温和1~2倍": (V > v[5]) & (V < 2 * v[5]),
        "量：涨停前缩量(5日<60日的0.7)": v[5] < .7 * v[60], "量：涨停前已放量(5日>20日的1.3)": v[5] > 1.3 * v[20],
        "涨幅：前20日涨<10%": y1(r20) < .10, "涨幅：前20日涨>20%": y1(r20) > .20, "K线：低开高走实体板": (C / O - 1) >= .08, "K线：高开板(高开≥5%)": O / PC >= 1.05,
        "股性：60日内有过涨停": y1(K["fx"]["60日涨停次数"]) > 0, "换手：前5日日均<2%": y1(turn5) < .02, "业绩：不连亏且盈利": ~K["lossy"], "业绩：扣非同比改善": K["yoyup"],
        "行业：当天同行业涨停≥5只": izt >= 5, "行业：当天同行业只有它涨停": izt <= 1, "情绪：涨停家数高于20日均": np.broadcast_to(hot[:, None], C.shape), "情绪：市场最高板≤4": np.broadcast_to((top <= 4)[:, None], C.shape),
        "情绪：市场最高板≥7": np.broadcast_to((top >= 7)[:, None], C.shape)}
    nm = list(M) + ["次日：低开", "次日：高开0~3%", "次日：高开3~7%", "次日：高开≥7%"]
    print(f"{len(nm)} 个条件  {time.time() - t0:.0f}s", flush=True)

    def sim(ti, ji, hold=None, sl=None, tp=None, ride=False):
        e = ti + 1
        op, res, done = O[e, ji], np.full(len(ti), np.nan), np.zeros(len(ti), bool)
        mx = 15 if ride else hold
        for k in range(1, mx + 10):                             # k=1 是第 2 天
            d = np.minimum(e + k, n - 1)
            live = ~done & (e + k < n) & T[d, ji]
            o, h, l, c = O[d, ji], H[d, ji], L[d, ji], C[d, ji]
            ok = live & ~((h <= l * 1.0001) & (c <= PC[d, ji] * (1 - LIM[d, ji] + .003)))
            if k > mx - 1:
                x = c if k == mx - 1 else o
                res[ok] = x[ok]
                done |= ok
                continue
            if sl:
                a = ok & (l <= op * (1 - sl))
                res[a], done = np.minimum(o, op * (1 - sl))[a], done | a
                a = ok & ~a & (h >= op * (1 + tp))
                res[a], done = np.maximum(o, op * (1 + tp))[a], done | a
            elif ride:
                a = ok & ~zt[d, ji]
                res[a], done = c[a], done | a
            elif k == hold - 1:
                res[ok], done = c[ok], done | ok
        return res / op - 1 - COST
    EX = {"第2天收盘": dict(hold=2), "第3天收盘": dict(hold=3), "第5天收盘": dict(hold=5), "第10天收盘": dict(hold=10), "止损5%止盈10%": dict(hold=10, sl=.05, tp=.10), "不涨停就卖": dict(ride=True)}
    yz = H <= L * 1.0001
    rng = np.random.default_rng(0)
    for sig, S in (("首板", lb == 1), ("二板", lb == 2)):
        ti, ji = np.nonzero((S & U & ~yz)[s0:n - 2])
        ti = ti + s0
        k = T[ti + 1, ji] & (O[ti + 1, ji] < C[ti, ji] * (1 + LIM[ti + 1, ji] - .003))
        ti, ji = ti[k], ji[k]
        gap = O[ti + 1, ji] / C[ti, ji] - 1
        X = np.stack([np.nan_to_num(M[q][ti, ji].astype(float)) for q in M] + [gap < 0, (gap >= 0) & (gap < .03), (gap >= .03) & (gap < .07), gap >= .07], 1).astype(np.float32)
        tr = ti < sp
        iu = np.triu_indices(X.shape[1], 1)
        PX = X[:, iu[0]] * X[:, iu[1]]
        Y = {q: sim(ti, ji, **a) for q, a in EX.items()}
        yr = dates[ti].year.values
        print(f"\n######## {sig}买入：能买到 {tr.sum()} + {(~tr).sum()} 次  {time.time() - t0:.0f}s")
        for q, y in Y.items():
            a, b = y[tr & np.isfinite(y)], y[~tr & np.isfinite(y)]
            print(f"不加条件，{q}：{P(a.mean())} 胜{(a > 0).mean():.0%} / {P(b.mean())} 胜{(b > 0).mean():.0%}")
        y = Y["不涨停就卖"]
        print("单个条件（不涨停就卖）：训练 / 验证")
        for i, q in enumerate(nm):
            g = X[:, i] > 0
            a, b = y[g & tr & np.isfinite(y)], y[g & ~tr & np.isfinite(y)]
            print(f"  {q}：{len(a)}次 {P(a.mean())} 胜{(a > 0).mean():.0%} / {len(b)}次 {P(b.mean())} 胜{(b > 0).mean():.0%}")

        def search(y, w):
            """返回 1~3 个条件全部组合的 次数、平均、t。"""
            g = w & np.isfinite(y)
            A, B, z = X[g], PX[g], y[g].astype(np.float32)
            out = []
            for Q, R_ in ((A, None), (B, None), (B, A)):
                if R_ is None:
                    c, s, s2 = Q.sum(0), z @ Q, (z ** 2) @ Q
                else:
                    c, s, s2 = (np.concatenate([(Q[i:i + 6000] * f[i:i + 6000, None]).T @ R_[i:i + 6000] for i in [0]]) if False else (Q * f[:, None]).T @ R_ for f in (np.ones_like(z), z, z ** 2))
                    j, kk = iu
                    keep = np.arange(R_.shape[1])[None] > kk[:, None]
                    c, s, s2 = c[keep], s[keep], s2[keep]
                mu = s / np.maximum(c, 1)
                out.append(np.stack([c, mu, mu / np.sqrt(np.maximum(s2 / np.maximum(c, 1) - mu ** 2, 1e-9) / np.maximum(c, 1))], 1))
            return np.concatenate(out)
        kk = np.arange(X.shape[1])[None] > iu[1][:, None]
        pi, qi = np.nonzero(kk)
        names = [(i,) for i in range(X.shape[1])] + list(zip(*iu)) + [(iu[0][a], iu[1][a], b) for a, b in zip(pi, qi)]
        rows, null = [], []
        for q, y in Y.items():
            a, b = search(y, tr), search(y, ~tr)
            rows.append(np.column_stack([np.full(len(a), list(Y).index(q)), np.arange(len(a)), a, b]))
            if q in ("第5天收盘", "不涨停就卖"):
                g = np.flatnonzero(tr & np.isfinite(y))
                for _ in range(5):
                    z = y.copy()
                    z[g] = y[rng.permutation(g)]
                    x = search(z, tr)
                    null.append(x[x[:, 0] >= MINN, 2].max())
        D = pd.DataFrame(np.concatenate(rows), columns="e i n1 m1 t1 n2 m2 t2".split())
        D = D[(D.n1 >= MINN) & (D.n2 >= 50)]
        print(f"组合 {len(D)} 种：训练期赚钱 {(D.m1 > 0).mean():.1%}，两段都赚钱 {((D.m1 > 0) & (D.m2 > 0)).mean():.1%}，两段 t 都 > 2：{((D.t1 > 2) & (D.t2 > 2)).sum()} 种；训 / 验排名相关 {D.m1.rank().corr(D.m2.rank()):+.2f}")
        print(f"训练期最高 t = {D.t1.max():.2f}；把收益随机打乱后也能挑出的最高 t：{np.sort(null).round(2).tolist()}")
        D = D.sort_values("t1", ascending=False)
        for x in (10, 50, 200):
            print(f"训练前 {x} 名：训练 {P(D.head(x).m1.mean())} → 验证 {P(D.head(x).m2.mean())}，验证期赚钱的 {(D.head(x).m2 > 0).mean():.0%}")
        lab = lambda x: " + ".join(nm[z] for z in names[int(x.i)])  # noqa: E731
        for x in D.head(10).itertuples():
            print(f"  {lab(x)} | {list(Y)[int(x.e)]} | {x.n1:.0f}次 {P(x.m1)} t{x.t1:.1f} / {x.n2:.0f}次 {P(x.m2)} t{x.t2:.1f}")
        G = D[(D.m1 > 0) & (D.m2 > 0)].assign(z=lambda q: np.minimum(q.t1, q.t2)).sort_values("z", ascending=False)
        print("两段都赚钱里最稳的（看过验证期才挑的，只供参考）：")
        for x in G.head(8).itertuples():
            ii = list(names[int(x.i)])
            g = X[:, ii].all(1)
            yy = Y[list(Y)[int(x.e)]]
            yv = pd.Series(yy[g]).groupby(yr[g]).mean()
            dy = pd.Series(yy[g]).groupby(ti[g]).mean()
            print(f"  {lab(x)} | {list(Y)[int(x.e)]} | {x.n1:.0f}次 {P(x.m1)} t{x.t1:.1f} / {x.n2:.0f}次 {P(x.m2)} t{x.t2:.1f} | 胜率 {(yy[g] > 0).mean():.0%} | 赚钱年份 {(yv > 0).sum()}/{len(yv)} | 按天平均 {P(dy.mean())}")
        # 逐年滚动
        cube = []
        for y_ in range(2020, 2027):
            best = None
            for q, y in Y.items():
                x = search(y, yr < y_)
                x[x[:, 0] < MINN, 2] = -9
                i = int(np.argmax(x[:, 2]))
                if best is None or x[i, 2] > best[0]:
                    best = (x[i, 2], q, i)
            g = X[:, list(names[best[2]])].all(1) & (yr == y_)
            z = Y[best[1]][g]
            z = z[np.isfinite(z)]
            cube.append(z)
            print(f"  {y_} 年用以前数据挑的：{' + '.join(nm[a] for a in names[best[2]])} | {best[1]} → 当年 {len(z)} 次 {P(z.mean() if len(z) else np.nan)}")
        z = np.concatenate(cube)
        print(f"逐年滚动合计：{len(z)} 次，平均 {P(z.mean())}，胜率 {(z > 0).mean():.0%}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
