"""我的龙头搭配：机器学习 + 启动日抓取。逐年滚动：每年只用以前的数据训练，预测下一年。

注意：2026-12-22 第一次运行的结果作废。成交额、换手率用现在的股本倒推，混进了"以后会不会送股拆股"的未来信息，要用真实股本修正后重跑。

    python scripts/leader_model.py          # 需要 scikit-learn（只做研究用，不在 requirements.txt）
买入对象（分开训练）：
  涨停：当天涨停（不含一字板），第二天开盘买
  启动日：当天涨 3%~9%（没涨停）、主力净流入占比全市场前 10%、前 20 天涨幅 < 10%，第二天开盘买
卖法：不涨停就卖（涨停）；拿 5 天、最高收盘回落 5% 就卖（启动日）。成本 0.3%
每天只买模型打分最高的几只，而且预测收益要 > 0。需要 short_factors.py prep、flow_test.py prep 的缓存。
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
BASE = Path(os.environ.get("COMBO_CACHE", tempfile.gettempdir()))
np.seterr(all="ignore")
COST = .003 + float(os.environ.get("LM_EXTRA", 0))      # LM_EXTRA：额外滑点
NOGAP = bool(os.environ.get("LM_NOGAP"))               # 不用第二天开盘涨幅（前一晚就定好名单）
QUICK = bool(os.environ.get("LM_QUICK"))
G = {}


def P(x, nd=2):
    return "-" if not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def exits(ti, ji, mode):
    """返回 (收益, 卖出日)。ride：第 2 天起收盘没涨停就卖（最多 15 天）；trail：最高收盘回落 5% 或满 10 天；fix5：第 5 天收盘。"""
    C, O, H, L, PC, T, LIM, zt = (G[k] for k in ("C", "O", "H", "L", "PC", "T", "LIM", "zt"))
    n = len(C)
    e, op = ti + 1, O[ti + 1, ji]
    res, day, done = np.full(len(ti), np.nan), np.full(len(ti), -1), np.zeros(len(ti), bool)
    mx = {"ride": 15, "trail": 10, "fix5": 5}[mode]
    peak = C[e, ji].copy()
    for k in range(1, mx + 12):
        d = np.minimum(e + k, n - 1)
        live = ~done & (e + k < n) & T[d, ji]
        c = C[d, ji]
        ok = live & ~((H[d, ji] <= L[d, ji] * 1.0001) & (c <= PC[d, ji] * (1 - LIM[d, ji] + .003)))
        peak = np.where(live, np.maximum(peak, c), peak)
        q = {"ride": ~zt[d, ji], "trail": c <= peak * .95, "fix5": np.zeros(len(ti), bool)}[mode] | (k >= mx - 1)
        a = ok & q
        res[a], day[a] = c[a] / op[a] - 1 - COST, d[a]
        done |= a
    return res, day


def acct(a):
    """5 只小账户：picks = {信号日: [按分数排好的 (列, 卖出日)]}。"""
    picks, slots, s, e = a
    C, O = G["C"], G["O"]
    cash, pos, cv = 1.0, {}, []
    for d in range(s, e):
        eq = cash + sum(x[0] * C[d - 1, j] for j, x in pos.items())
        for j, sd in picks.get(d - 1, []):
            if len(pos) >= slots or j in pos:
                continue
            amt = min(eq / slots, cash)
            if amt < eq / slots * .5:
                break
            pos[j] = (amt / (O[d, j] * (1.00125 + COST - .003)), sd)
            cash -= amt
        for j in [j for j, x in pos.items() if x[1] == d]:
            cash += pos.pop(j)[0] * C[d, j] * .99825
        cv.append(cash + sum(x[0] * C[d, j] for j, x in pos.items()))
    return np.array(cv)


def main():
    t0 = time.time()
    K, F = pd.read_pickle(BASE / os.environ.get("SHORT_CACHE", "short_cache.pkl")), pd.read_pickle(BASE / "flow_cache.pkl")
    f8 = lambda k: K[k].astype(np.float64)  # noqa: E731
    C, O, H, L, PC, V, r, LIM, T = f8("C"), f8("O"), f8("H"), f8("L"), f8("PC"), f8("V"), f8("r"), f8("LIM"), K["T"]
    dates, n = K["dates"], len(C)
    s0 = int(dates.searchsorted(pd.Timestamp("2016-10-10")))
    cy = np.array([c[2:5] in ("300", "301", "302") for c in K["codes"]])
    Uc = K["Ucnt"]
    U, zt, dt = Uc & ~cy[None], K["zt"] & T, K["dt"] & T
    G.update(C=C, O=O, H=H, L=L, PC=PC, T=T, LIM=LIM, zt=zt)
    lb = np.zeros(C.shape, np.int16)
    for t in range(1, n):
        lb[t] = np.where(zt[t], lb[t - 1] + 1, 0)
    lag = lambda x, k=1: np.vstack([np.full((k, x.shape[1]), np.nan), x[:-k]])  # noqa: E731
    D = pd.DataFrame
    Cd, Vd, val = D(C), D(np.where(T, V, np.nan)), D(K["fx"]["今日成交额"].astype(np.float64))
    sm = lambda x, k: D(x).rolling(k, min_periods=max(1, int(k * .7))).sum().values  # noqa: E731
    X = {}
    for k in (5, 10, 20, 60, 120, 250):
        m = Cd.rolling(k, min_periods=int(k * .7)).mean().values
        X[f"离{k}日线"] = C / m - 1
        if k in (20, 60):
            X[f"{k}日线斜率"] = m / lag(m, 5) - 1
    for k in (3, 10, 20, 60, 120):
        X[f"{k}日涨幅"] = C / lag(C, k) - 1
    X["前高距离60"] = C / D(H).shift(1).rolling(60, min_periods=30).max().values - 1
    X["离250日高点"], X["离60日低点"] = K["fx"]["离250日高点"], K["fx"]["离60日低点"]
    X["20日振幅"] = D(H).shift(1).rolling(20).max().values / D(L).shift(1).rolling(20).min().values - 1
    v5, v20, v60 = (Vd.shift(1).rolling(k, min_periods=3).mean().values for k in (5, 20, 60))
    X |= {"量/5日": V / v5, "量/60日": V / v60, "前5日/前60日量": v5 / v60, "5日换手": K["fx"]["5日换手"], "成交额": np.log(val.rolling(20, min_periods=10).mean().values),
          "波动20": D(r).rolling(20, min_periods=15).std().values, "当天涨幅": r, "开盘涨幅": O / PC - 1, "实体": C / O - 1, "上影": K["fx"]["今日上影线"], "下影": K["fx"]["今日下影线"],
          "连板数": lb.astype(float), "60日涨停次数": K["fx"]["60日涨停次数"], "20日跌停次数": sm(dt.astype(float), 20), "主力1日": F["BIG"] / val.values, "主力5日": sm(F["BIG"], 5) / sm(val, 5),
          "主力20日": sm(F["BIG"], 20) / sm(val, 20), "资金5日": sm(F["NET"], 5) / sm(val, 5), "业绩跌幅打分": K["score"], "亏损": K["lossy"].astype(float), "业绩改善": K["yoyup"].astype(float)}
    ind = pd.factorize(K["ind"])[0]
    iz, ir1 = np.zeros(C.shape, np.float32), np.zeros(C.shape, np.float32)
    for g in range(ind.max() + 1):
        q = ind == g
        iz[:, q] = (zt & Uc)[:, q].sum(1)[:, None]
        ir1[:, q] = np.nanmean(np.where(Uc[:, q], r[:, q], np.nan), 1)[:, None]
    X |= {"行业涨停数": iz, "行业当天涨幅": ir1, "行业5日涨幅": K["fx"]["行业5日涨幅"]}
    nz, nd = (zt & Uc).sum(1).astype(float), K["ndt"].astype(float)
    prem = np.array([np.nan] + [np.nanmean(r[t][zt[t - 1] & Uc[t - 1]]) if (zt[t - 1] & Uc[t - 1]).any() else np.nan for t in range(1, n)])
    mk = np.nan_to_num(K["mk"])
    lm = np.log1p(mk)
    since = np.full(n, 250.0)
    z = 250
    for t in range(n):
        z = 0 if K["ndt"][t] >= 50 else z + 1
        since[t] = min(z, 250)
    s1 = lambda x, k: pd.Series(x).rolling(k, min_periods=2).mean().values  # noqa: E731
    MKT = {"涨停家数": nz, "涨停/20日均": nz / s1(nz, 20), "跌停家数": nd, "跌停5日均": s1(nd, 5), "市场最高板": lb.max(1).astype(float), "昨日涨停溢价": prem, "涨停溢价5日": s1(prem, 5),
           "大盘1日": mk, "大盘5日": s1(lm, 5) * 5, "大盘20日": s1(lm, 20) * 20, "站上20日线占比": ((X["离20日线"] > 0) & Uc).sum(1) / Uc.sum(1).clip(1), "距上次恐慌天数": since}
    gap = np.vstack([O[1:] / C[:-1] - 1, np.full((1, C.shape[1]), np.nan)])
    can = np.zeros(C.shape, bool)
    can[:-1] = T[1:] & (O[1:] < C[:-1] * (1 + LIM[1:] - .003))
    b5 = D(np.where(U, F["BIG"] / val.values, np.nan)).rank(axis=1, pct=True).values
    EV = {"涨停": (U & zt & ~(H <= L * 1.0001), "ride"), "启动日": (U & ~zt & (r >= .03) & (r < .09) & (b5 >= .90) & (lag(X["20日涨幅"]) < .10), "trail")}
    yr, mon = dates.year.values, dates.to_period("M").astype(str).values
    s_eval = int(dates.searchsorted(pd.Timestamp("2019-01-01")))
    print(f"特征 {len(X) + len(MKT) + 1} 个  {time.time() - t0:.0f}s", flush=True)
    from anchor_vs_js import stats
    for lab, (S, mode) in EV.items():
        if QUICK and lab != "涨停":
            continue
        S = S & can
        S[:s0] = False
        S[n - 3:] = False
        ti, ji = np.nonzero(S)
        y, sd = exits(ti, ji, mode)
        y5, _ = exits(ti, ji, "fix5")
        A = np.column_stack([x[ti, ji] for x in X.values()] + [gap[ti, ji] * (np.nan if NOGAP else 1)] + [x[ti] for x in MKT.values()]).astype(np.float32)
        A[~np.isfinite(A)] = np.nan
        ns = len(X) + 1
        names = list(X) + ["次日高开"] + list(MKT)
        ok = np.isfinite(y)
        w = (ti >= s_eval) & ok
        print(f"\n######## {lab}：{len(ti)} 次。不挑：2019–2022 {P(y[w & (ti < K_sp(dates))].mean())}，2023 至今 {P(y[w & (ti >= K_sp(dates))].mean())}；固定拿 5 天 {P(np.nanmean(y5[w]))}")
        pred = {}
        for ver, cols in (("全部指标", slice(None)), ("只用个股指标", slice(0, ns)), ("只用大盘情绪", slice(ns, None)))[: 1 if QUICK else 3]:
            p = np.full(len(ti), np.nan)
            for a in range(2019, 2027):
                cut = int(dates.searchsorted(pd.Timestamp(f"{a}-01-01")))
                q = ok & (sd < cut) & (sd >= 0)                             # 卖出日也要在训练截止之前
                g = yr[ti] == a
                yy = np.clip(y[q], -.15, .30)
                p[g] = np.mean([HistGradientBoostingRegressor(max_iter=150, learning_rate=.04, max_leaf_nodes=12, min_samples_leaf=300, l2_regularization=5, max_features=.4, random_state=i).fit(A[q][:, cols], yy).predict(A[g][:, cols]) for i in range(3)], 0)
            pred[ver] = p
            o = []
            for u, v_ in ((2019, 2022), (2023, 2026)):
                g = ok & (yr[ti] >= u) & (yr[ti] <= v_)
                rk = pd.Series(p[g]).rank(pct=True).values
                yy = y[g]
                o.append(f"最高10% {P(yy[rk > .9].mean())} 胜{(yy[rk > .9] > 0).mean():.0%}，最低10% {P(yy[rk <= .1].mean())}，相关{np.corrcoef(rk, pd.Series(yy).rank())[0, 1]:+.3f}")
            print(f"{ver}：2019–2022 {o[0]} ｜ 2023 至今 {o[1]}  {time.time() - t0:.0f}s", flush=True)
        p = pred["全部指标"]
        for top, th in ((1, 0), (2, 0), (5, 0), (2, .01), (5, .01), (5, .02)):
            q = ok & (ti >= s_eval) & (p > th)
            df = pd.DataFrame(dict(t=ti[q], j=ji[q], p=p[q], y=y[q], s=sd[q])).sort_values(["t", "p"], ascending=[True, False]).groupby("t").head(top)
            pk = {t: list(zip(g.j, g.s)) for t, g in df.groupby("t")}
            e = pd.Series(acct((pk, 5, s_eval, n)), index=dates[s_eval:])
            st = stats(e)
            cell = []
            for u, v_ in ((2019, 2022), (2023, 2026)):
                g = df[(yr[df.t] >= u) & (yr[df.t] <= v_)]
                c = (g.y - g.y.mean()).groupby(mon[g.t]).sum()
                cell.append(f"{len(g)}笔 {P(g.y.mean())} 胜{(g.y > 0).mean():.0%} t{g.y.mean() / (np.sqrt((c ** 2).sum()) / len(g)):.1f}" if len(g) > 10 else f"{len(g)}笔")
            near = since[df.t] <= 15
            print(f"每天最多 {top} 只、预测 >{th:.0%} | {cell[0]} / {cell[1]} | 5 只账户 2019–2022 {P(st['train'], 1)}、2023 至今 {P(st['valid'], 1)}、回撤 {P(st['mdd'], 1)} | 恐慌后 15 天内的占 {near.mean():.0%}：{P(df.y[near].mean())}，其他时间 {P(df.y[~near].mean())}")
        # 哪些指标重要：打乱一项看相关下降多少（最后一个模型，2023 以后）
        cut = K_sp(dates)
        q, g = ok & (sd < cut) & (sd >= 0), ok & (ti >= cut)
        mdl = HistGradientBoostingRegressor(max_iter=150, learning_rate=.04, max_leaf_nodes=12, min_samples_leaf=300, l2_regularization=5, max_features=.4, random_state=0).fit(A[q], np.clip(y[q], -.15, .30))
        rg = np.random.default_rng(0)
        sub = rg.choice(np.flatnonzero(q), 15000, replace=False)
        b0 = np.corrcoef(mdl.predict(A[sub]), y[sub])[0, 1]
        imp = []
        for i, k in enumerate(names):
            B = A[sub].copy()
            B[:, i] = rg.permutation(B[:, i])
            imp.append((b0 - np.corrcoef(mdl.predict(B), y[sub])[0, 1], k))
        print("模型最看重的指标：", "、".join(k for _, k in sorted(imp, reverse=True)[:10]), f" {time.time() - t0:.0f}s")


def K_sp(dates):
    return int(dates.searchsorted(pd.Timestamp("2023-01-01")))


if __name__ == "__main__":
    main()
