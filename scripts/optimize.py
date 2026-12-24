"""优化测试：方案和判定标准写在 reports/optimize_20261224.md 第一节（先于结果提交），这里只负责算。

    python scripts/optimize.py pbq                           # 2005 年以来每个月全市场的市净率中位数（T2 要用；先下载好 2005–2010 年的数据）
    python scripts/optimize.py base old|full|pre             # 三个主策略的曲线（含"每样多拿一倍"），先跑过 oos_test.py run
    python scripts/optimize.py run old|full|pre [编号 ...]    # 跑各种改法，结果存 DIR/<段>/opt.pkl
    python scripts/optimize.py show old full [pre]           # 对照原做法，按写好的标准判定
选股、成交、成本都和 factor_portfolio.simulate / backtest_main 一样：周末收盘排名，第二天开盘成交，开盘涨停买不进、一字跌停卖不出。
空着的钱按年息 1.5% 算。
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd

import backtest_main as bm
import oos_test
import small_account as sa
from anchor_vs_js import stats
from factor_portfolio import simulate
from oos_fetch import DIR
from screener import store

CASH = .015 / 244
SIDE = .0015                    # 单边成本：佣金 0.025% + 滑点 0.1% + 半个印花税 0.025%
RUNS = 60
G = {}
P = lambda x, n=1: "-" if x is None or not np.isfinite(x) else f"{x * 100:+.{n}f}%"  # noqa: E731


# ---------------------------------------------------------------- 数据

def load(kind):
    oos_test.patch(kind)
    K = pd.read_pickle(bm.BASE / "best.pkl")
    D, U = K["D"], K["univ"]
    d, s0, n = D["dates"], D["start_i"], len(D["dates"])
    wk = [i for i in range(s0 - 1, n - 1) if D["is_last"][i]]
    C, O = D["C"], D["O"]
    r = np.full(C.shape, np.nan)
    r[1:] = C[1:] / C[:-1] - 1
    r[~np.isfinite(O)] = np.nan                                       # 停牌的日子不算
    v120 = pd.DataFrame(r).rolling(120, min_periods=60).std().values[wk]
    ix = store.read_meta("index").set_index("date")["close"].astype(float)
    ix.index = pd.to_datetime(ix.index)
    h = pd.read_parquet(DIR / "hs300.parquet").set_index("date").close.astype(float)
    ind = store.read_meta("industry").drop_duplicates("code").set_index("code")["industry"].reindex(K["codes"]).fillna("?").values
    p = lambda x: pd.DataFrame(np.where(U[wk], x, np.nan)).rank(axis=1, pct=True).values  # noqa: E731
    v, t, b, e = 1 - p(K["vol20"][wk]), 1 - p(K["turn"][20][wk]), p(K["bp"][wk]), p(K["ep"][wk])
    good = U[wk] & ~K["lossy"][wk]
    S = {"SP": -K["rp"][wk], "S1": v + t + b + e, "S3": (1 - p(v120)) + (1 - p(K["turn"][120][wk])) + b, "AN": -K["turn"][120][wk]}
    G.update(kind=kind, d=d[s0:], D=D, s0=s0, wk=wk, order={k: order(np.where(good, x, np.nan)) for k, x in S.items()}, ind=pd.factorize(ind)[0], bank=ind == "银行",
             ma=(h / h.rolling(200).mean()).reindex(d).ffill().values, n=n)


def order(s):
    """每个调仓日按分数从高到低排好的列号（没资格的不在里面）。"""
    out = []
    for row in s:
        j = np.flatnonzero(np.isfinite(row))
        out.append(j[np.argsort(-row[j], kind="stable")])
    return out


ME = pd.date_range("2005-06-30", "2026-12-31", freq="ME")


def _pb(c):
    """一只股票每个月底的市净率：当时的股价 × 当时财报里的股本 ÷ 净资产。"""
    from start_test import avail
    g, px = DIR / "fin" / f"{c}.parquet", []
    if not g.exists():
        return None
    for k in ("pre_raw", "pre_dead"):
        f = DIR / k / f"{c}.parquet"
        if f.exists():
            t = pd.read_parquet(f, columns=["date", "close", "volume"])
            t = t[(t.close > 0) & (t.volume > 0)]
            px.append(pd.Series(t.close.values, index=pd.DatetimeIndex(pd.to_datetime(t.date))))
    f = DIR / "real" / f"{c}.parquet"
    if f.exists():
        t = pd.read_parquet(f, columns=["date", "px", "amt"])
        t = t[(t.px > 0) & (t.amt.abs() > 0)]
        px.append(pd.Series(t.px.values, index=pd.DatetimeIndex(pd.to_datetime(t.date))))
    px = [x for x in px if len(x)]
    f = pd.read_parquet(g).sort_values("period")
    f = f[f.period >= "2003-12-31"]
    if not px or len(f) < 5:
        return None
    s = pd.concat(px)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    m = s.groupby(s.index.to_period("M")).last().reindex(ME.to_period("M")).values
    i = np.searchsorted(np.array([avail(x) for x in f.period], dtype="datetime64[ns]"), ME.values.astype("datetime64[ns]"), side="right") - 1
    z = lambda x: np.where(i >= 0, x.ffill().values.astype(float)[np.maximum(i, 0)], np.nan)  # noqa: E731
    eq = z(f["equity"])
    return np.where(eq > 0, m * z(f["cap"]) / eq, np.nan)


def pbq():
    """全市场市净率中位数，和它在"到当时为止"的历史里排第几（满 12 个月才算）。"""
    from oos_fetch import dead_codes, old_codes
    with mp.get_context("fork").Pool(4) as p:
        A = np.array([x for x in p.map(_pb, old_codes() + dead_codes(), chunksize=40) if x is not None])
    A = np.where(A < 100, A, np.nan)
    s = pd.Series(np.nanmedian(A, axis=0), index=ME.to_period("M"))[np.isfinite(A).sum(0) > 500]
    q = {m: float((s.iloc[:i + 1] <= s.iloc[i]).mean()) for i, m in enumerate(s.index) if i >= 11}
    pd.to_pickle(q, DIR / "pbq.pkl")
    s.to_pickle(DIR / "pb_month.pkl")
    for m in ("2005-06", "2005-11", "2006-12", "2007-05", "2007-10", "2008-10", "2009-12", "2010-12", "2012-11", "2015-05", "2016-12", "2018-12", "2021-12", "2024-01", "2025-12", str(s.index[-1])):
        k = pd.Period(m, "M")
        print(m, f"{int(np.isfinite(A).sum(0)[ME.to_period('M').get_loc(k)])} 只，市净率中位 {s.get(k, np.nan):.2f}，到当时为止排在 {q.get(k, np.nan):.0%}")


# ---------------------------------------------------------------- 简单做法类：按排名拿 N 只

def hold(key, N=20, buffer=3, off=0, cap=None):
    """cap：同一行业最多几只。返回 (每天收益, 其中隔夜的部分, 每年买入笔数, 平均银行占比, 平均持仓只数)。"""
    D, s0, n = G["D"], G["s0"], G["n"]
    O, C, H, lim, bc = D["O"], D["C"], D["H"], D["lim"], D["bc"]
    kb, ks = (1 + bc["slippage"]) * (1 + bc["commission"]), (1 - bc["slippage"]) * (1 - bc["commission"] - bc["stamp_tax"])
    plan = {t + 1: G["order"][key][i] for i, t in enumerate(G["wk"]) if i % 4 == off}
    cash, pos, nb, bank, cnt = 1.0, {}, 0, 0.0, 0
    ret, on, prev = np.zeros(n - s0), np.zeros(n - s0), 1.0
    for t in range(s0, n):
        op = {j: O[t, j] if np.isfinite(O[t, j]) else C[t - 1, j] for j in pos}
        eq = cash + sum(sh * op[j] for j, sh in pos.items())
        on[t - s0] = eq / prev - 1
        if t in plan:
            rk = plan[t]
            zone = set(rk[:N * buffer].tolist())
            for j in [j for j in pos if j not in zone]:
                if not np.isfinite(O[t, j]) or H[t, j] <= C[t - 1, j] * (1 - lim[j] + .003):
                    continue
                cash += pos.pop(j) * O[t, j] * ks
            for j in rk[:N if cap is None else N * buffer].tolist():
                if len(pos) >= N:
                    break
                if j in pos or not np.isfinite(O[t, j]) or O[t, j] >= C[t - 1, j] * (1 + lim[j] - .003):
                    continue
                if cap is not None and sum(G["ind"][i] == G["ind"][j] for i in pos) >= cap:
                    continue
                amt = min(eq / N, cash / (1 + bc["commission"]))
                if amt <= eq * .002:
                    break
                pos[j] = amt / (O[t, j] * (1 + bc["slippage"]))
                cash -= amt * (1 + bc["commission"])
                nb += 1
        v = cash + sum(sh * C[t, j] for j, sh in pos.items())
        ret[t - s0] = v / prev - 1
        prev = v
        bank += sum(sh * C[t, j] for j, sh in pos.items() if G["bank"][j]) / v
        cnt += len(pos)
    y = (n - s0) / 244
    return ret, on, nb / y, bank / (n - s0), cnt / (n - s0)


def _hold(a):
    return hold(*a)


def scale(ret, on, w):
    """按 w（每天收盘定、第二天开盘生效的仓位）缩放：隔夜按旧仓位，日内按新仓位，换仓收成本，空着的钱生息。"""
    out, w0 = np.empty(len(ret)), 1.0
    for i in range(len(ret)):
        w1 = w[i]
        x = 1 + w0 * on[i]
        x *= 1 - abs(w1 - w0) * SIDE
        x *= 1 + w1 * ((1 + ret[i]) / (1 + on[i]) - 1)
        out[i] = x + (1 - w1) * CASH - 1
        w0 = w1
    return out


def weights(rule, ret, off):
    """每个调仓日收盘定仓位，下一个交易日起生效。返回每天用的仓位。"""
    n, s0, dates = len(ret), G["s0"], G["D"]["dates"]

    def at(t):
        if rule == "T1":
            return 1.0 if not np.isfinite(G["ma"][t]) or G["ma"][t] >= 1 else .5
        if rule == "T2":
            q = G["pbq"].get(dates[t].to_period("M") - 1, np.nan)      # 上个月底的估值分位，不用当月的
            return 1.0 if not np.isfinite(q) or q <= .5 else 1.5 - q
        k = t - s0 + 1                                                # T3：过去 60 天组合自己的波动
        return min(1.0, .20 / (np.std(ret[k - 60:k]) * np.sqrt(244))) if k >= 60 else 1.0
    w, cur = np.ones(n), 1.0
    wk = {t for i, t in enumerate(G["wk"]) if i % 4 == off}
    if s0 - 1 in wk:
        cur = at(s0 - 1)
    for i in range(n):
        w[i] = cur
        if i + s0 in wk:
            cur = at(i + s0)
    return w


# ---------------------------------------------------------------- 三个主策略和搭配

def base(kind):
    """三个主策略的曲线：原样的取自 oos_test.py run；"每样多拿一倍"现算。独立思考另存每天是不是拿着股票。"""
    import panic as pn
    t0 = time.time()
    oos_test.patch(kind)
    x = pd.read_pickle(DIR / kind / "curves.pkl")
    d = x["d"]
    K = pd.read_pickle(bm.BASE / "best.pkl")
    D, U = K["D"], K["univ"]
    s0 = D["start_i"]
    import best_grid as bg
    S = K["filt"] & (K["rp"] <= .10)
    for k in bg.COND:
        if k != "60线":
            S = S & K["comp"][k]
    sa.G.update(D)
    sa.G["S"] = S
    sa.TP, sa.HOLD = .25, 60
    rb = [i for i in range(s0 - 1, len(D["dates"]) - 1) if D["is_last"][i]]
    s = pd.DataFrame(np.where(U[rb] & ~K["lossy"][rb], -K["turn"][120][rb], np.nan)).rank(axis=1, pct=True)
    with mp.get_context("fork").Pool(4) as p:
        js2 = [r[0] for r in p.map(sa.run_one, [("S", 10, i) for i in range(RUNS)], chunksize=2)]
    an2 = [simulate(D["O"], D["C"], D["H"], D["lim"], s.iloc[o::4].reset_index(drop=True), rb[o::4], 6, 3, D["bc"], s0)[0] for o in range(4)]
    del K, D, S, U
    sa.G.clear()
    keep = {}
    acc = pn.account

    def grab(a):
        if "m" not in keep:
            keep["m"], keep["sig"] = pn.G["pools"]["m"].copy(), pn.G["sig"].copy()
        return acc(a)
    pn.account = grab
    bm.part2(d)
    pn.account = acc
    # part2 里 top 是局部变量：把"前 5 名"换成"前 10 名"要重算一次打分，直接用 capital_tiers 存的前 20 名名单
    T = pd.read_pickle(DIR / kind / "tiers.pkl")
    M = np.zeros_like(keep["m"])
    for t, v in T["DL"].items():
        M[t, np.asarray(v, int)[:5]] = True
    same = (M == keep["m"])[list(T["DL"])].all(axis=1).mean()
    pn.G.update(pools={"m": M}, sig=keep["sig"])
    chk = pn.account(("m", 10, None, None, "one", 0))
    M2 = np.zeros_like(M)
    for t, v in T["DL"].items():
        M2[t, np.asarray(v, int)[:10]] = True
    pn.G["pools"], pn.N = {"m": M2}, 10
    dl2 = pn.account(("m", 10, None, None, "one", 0))[0]
    pn.N = 5
    pd.to_pickle(dict(js2=js2, an2=an2, dl2=dl2, dl=chk[0], eps=[t for t, _ in chk[1]]), DIR / kind / "opt_base.pkl")
    print(f"{kind} 名单和正式回测一样的恐慌日 {same:.0%}；独立思考 {P(stats(pd.Series(x['dl'], index=d))['cagr'])}（这里重算 {P(stats(pd.Series(chk[0], index=d))['cagr'])}）→ 拿 10 只 {P(stats(pd.Series(dl2, index=d))['cagr'])}；"
          f"静水 5 只 {P(np.median([stats(pd.Series(c, index=d))['cagr'] for c in x['js']]))} → 10 只 {P(np.median([stats(pd.Series(c, index=d))['cagr'] for c in js2]))}；压舱石 3 只 {P(np.mean([stats(pd.Series(c, index=d))['cagr'] for c in x['an']]))} → 6 只 {P(np.mean([stats(pd.Series(c, index=d))['cagr'] for c in an2]))}  {time.time() - t0:.0f}s")


R = lambda c: np.r_[np.asarray(c, float)[0] - 1, np.asarray(c, float)[1:] / np.asarray(c, float)[:-1] - 1]  # noqa: E731


def idle(r):
    """独立思考空仓的日子，钱放货币基金。"""
    return np.where(np.abs(r) > 1e-12, r, CASH)


def mix(d, parts, w):
    """几份钱各做各的，每年第一个交易日按 w 重新分，换手按单边 0.15% 算。"""
    new, w = np.r_[False, d.year[1:] != d.year[:-1]], np.asarray(w, float)
    X, v, o, last = np.array(parts).T, w.copy(), np.empty(len(d)), 1.0
    for t in range(len(d)):
        if new[t]:
            T = v.sum()
            v = (T - np.abs(v - T * w).sum() * SIDE) * w
        v = v * (1 + X[t])
        o[t] = v.sum() / last - 1
        last = v.sum()
    return o


def swap(sp, on, dl, starts, s0):
    """C4：平时全做简单做法；恐慌信号次日开盘抽一半去做独立思考，做完那轮次日开盘换回来。"""
    n, st = len(sp), sorted(t + 1 - s0 for t in starts if t + 1 - s0 < len(sp))
    inn = np.zeros(n, bool)
    for k, i in enumerate(st):                                        # 这一轮拿到哪天：下一轮开始前，最后一个有涨跌的日子
        z = np.flatnonzero(np.abs(dl[i:st[k + 1] if k + 1 < len(st) else n]) > 1e-12)
        if len(z):
            inn[i:i + z[-1] + 1] = True
    a, b, out = 1.0, 0.0, np.empty(n)
    for i in range(n):
        e0, day = a + b, (1 + sp[i]) / (1 + on[i])
        if inn[i] and b == 0:                                         # 开盘：卖掉一半，买独立思考的 5 只（它自己的买卖成本已经在 dl 里）
            x = a * (1 + on[i])
            a, b = x / 2 * day, x / 2 * (1 - SIDE) * (1 + dl[i])
        elif inn[i]:
            a, b = a * (1 + sp[i]), b * (1 + dl[i])
        else:                                                         # 昨天收盘已经卖完的，今天开盘换回来
            a, b = a * (1 + sp[i]) + b * (1 - SIDE) * day, 0.0
        out[i] = (a + b) / e0 - 1
    return out


# ---------------------------------------------------------------- 跑

SIMPLE, TIMING, MIX = ("SP", "S1", "S2", "S3"), ("T1", "T2", "T3"), ("MX", "C1", "C2", "C3", "C4", "C5")
NAME = {"SP": "简单做法（对照）", "S1": "S1 加低市盈率", "S2": "S2 单行业最多 1/5", "S3": "S3 看 120 日", "T1": "T1 跌破 200 日线减半", "T2": "T2 估值高减仓", "T3": "T3 按波动减仓",
        "MX": "三策略组合（对照）", "C1": "C1 四份平分", "C2": "C2 简单一半 + 三策略一半", "C3": "C3 简单 + 独立思考", "C4": "C4 简单打底，恐慌切一半", "C5": "C5 每样多拿一倍"}


def run(kind, keys):
    t0 = time.time()
    load(kind)
    f = DIR / "pbq.pkl"
    G["pbq"] = pd.read_pickle(f) if f.exists() else {}
    d, s0 = G["d"], G["s0"]
    jobs = {"SP": ("SP", 20, 3), "S1": ("S1", 20, 3), "S2": ("SP", 20, 3, 4), "S3": ("S3", 20, 3), "SP10": ("SP", 10, 3), "SP30": ("SP", 30, 3), "S210": ("SP", 10, 3, 2), "S230": ("SP", 30, 3, 6), "S110": ("S1", 10, 3), "S130": ("S1", 30, 3), "S310": ("S3", 10, 3), "S330": ("S3", 30, 3)}
    todo = [(k, o) for k in jobs for o in range(4)]
    with mp.get_context("fork").Pool(4) as p:
        q = p.map(_hold, [(jobs[k][0], jobs[k][1], jobs[k][2], o, jobs[k][3] if len(jobs[k]) > 3 else None) for k, o in todo], chunksize=1)
    H = {}
    for (k, o), x in zip(todo, q):
        H.setdefault(k, []).append(x)
    ref = simulate(G["D"]["O"], G["D"]["C"], G["D"]["H"], G["D"]["lim"], pd.DataFrame([dict(zip(o, range(len(o), 0, -1))) for o in G["order"]["SP"][0::4]]).reindex(columns=range(G["D"]["C"].shape[1])), G["wk"][0::4], 20, 3, G["D"]["bc"], s0)[0]
    e = np.cumprod(1 + H["SP"][0][0])
    print(f"{kind} 选股类跑完 {time.time() - t0:.0f}s；和原来的模拟器对账：最大差 {np.abs(e / ref - 1).max():.1e}", flush=True)
    out = {"d": d, "info": {k: tuple(np.mean([y[i] for y in v]) for i in (2, 3, 4)) for k, v in H.items()}}
    for k in jobs:
        out[k] = [x[0] for x in H[k]]
    for k in TIMING:
        if k == "T2" and not G["pbq"]:
            continue
        w = [weights(k, x[0], o) for o, x in enumerate(H["SP"])]
        out[k] = [scale(x[0], x[1], a) for x, a in zip(H["SP"], w)]
        out["info"][k] = (float(np.mean(w)), float(np.min(w)), 0)
    f = DIR / kind / "opt_base.pkl"
    if f.exists():
        B, c = pd.read_pickle(f), pd.read_pickle(DIR / kind / "curves.pkl")
        sp, dl, dl2 = out["SP"], idle(R(B["dl"])), idle(R(B["dl2"]))
        js = [R(x) + .12 * CASH for x in c["js"][:RUNS]]              # 静水平均 12% 的钱闲着
        js2, an, an2 = [R(x) + .12 * CASH for x in B["js2"]], [R(x) for x in c["an"]], [R(x) for x in B["an2"]]
        q4 = range(RUNS)
        out["MX"] = [mix(d, [js[i], dl, an[i % 4]], [1 / 3] * 3) for i in q4]
        out["C1"] = [mix(d, [js[i], dl, an[i % 4], sp[i % 4]], [1 / 4] * 4) for i in q4]
        out["C2"] = [mix(d, [sp[i % 4], js[i], dl, an[i % 4]], [1 / 2, 1 / 6, 1 / 6, 1 / 6]) for i in q4]
        out["C3"] = [mix(d, [sp[i], dl], [1 / 2, 1 / 2]) for i in range(4)]
        out["C4"] = [swap(H["SP"][i][0], H["SP"][i][1], R(B["dl"]), B["eps"], s0) for i in range(4)]
        out["C5"] = [mix(d, [js2[i], dl2, an2[i % 4]], [1 / 3] * 3) for i in q4]
        out["JS"], out["DL"], out["AN"] = js, [dl], an
    pd.to_pickle(out, DIR / kind / "opt.pkl")
    print(f"{time.time() - t0:.0f}s")


def line(x, k):
    d = x["d"]
    q = pd.DataFrame([stats(pd.Series(np.cumprod(1 + r), index=d)) for r in x[k]])
    m = q.mean() if len(q) <= 4 else q.median()
    return m, pd.Series(np.mean([np.log1p(r) for r in x[k]], axis=0), index=d).resample("ME").sum()


def show(kinds, keys=None):
    X = {k: pd.read_pickle(DIR / k / "opt.pkl") for k in kinds}
    lab = {"pre": "2007–2010", "old": "2011–2016", "full": "2017 至今"}
    for grp, ref in ((SIMPLE + TIMING, "SP"), (MIX, "MX")):
        base_ = {k: line(X[k], ref) for k in kinds}
        for n in grp:
            if keys and n not in keys and n != ref:
                continue
            row, ok, ts = [], True, []
            for k in kinds:
                if n not in X[k]:
                    row.append(f"{lab[k]} -")
                    ok = False
                    continue
                m, mo = line(X[k], n)
                b, bo = base_[k]
                df = (mo - bo).values
                t = df.mean() / df.std(ddof=1) * np.sqrt(len(df)) if n != ref and df.std() > 0 else np.nan
                ts.append(df)
                good = m.sharpe > b.sharpe and m.mdd >= b.mdd - .02
                ok &= good
                row.append(f"{lab[k]} 年化 {P(m.cagr)} 回撤 {P(m.mdd, 0)} 夏普 {m.sharpe:.2f}" + ("" if n == ref else f"（{'✓' if good else '✗'} t={t:+.1f}）"))
            a = np.concatenate(ts) if ts else np.array([0.0])
            tail = "" if n == ref else f" ｜ {'入围' if ok else '不行'}，合起来每年差 {P(a.mean() * 12)}，t={a.mean() / a.std(ddof=1) * np.sqrt(len(a)):+.1f}"
            print(f"{NAME[n]}：" + "；".join(row) + tail)


def md():
    """结果表（Markdown），给报告用。"""
    ks = ("full", "old", "pre")
    X = {k: pd.read_pickle(DIR / k / "opt.pkl") for k in ks}
    print("| 改法 | 第一关 2017 至今 | 第二关 2011–2016 | 第三关 2007–2010（没人看过） | 三段合计每年差 | t 值 | 结果 |\n| --- | --- | --- | --- | --- | --- | --- |")
    for grp, ref in ((SIMPLE + TIMING, "SP"), (MIX, "MX")):
        B = {k: line(X[k], ref) for k in ks}
        for n in grp:
            cell, ok, df = [], [], []
            for k in ks:
                m, mo = line(X[k], n)
                g = m.sharpe > B[k][0].sharpe and m.mdd >= B[k][0].mdd - .02
                ok.append(g)
                df.append((mo - B[k][1]).values)
                cell.append(f"{P(m.cagr)} / {P(m.mdd, 0)} / {m.sharpe:.2f}" + ("" if n == ref else " ✓" if g else " ✗"))
            a = np.concatenate(df)
            tail = "| - | - | 对照 |" if n == ref else f"| {P(a.mean() * 12)} | {a.mean() / a.std(ddof=1) * np.sqrt(len(a)):+.1f} | {'通过' if all(ok) else '最后一关没过' if ok[0] and ok[1] else '前两关没过'} |"
            print(f"| {NAME[n]} | " + " | ".join(cell) + " " + tail)


if __name__ == "__main__":
    c, *a = sys.argv[1:]
    if c == "base":
        base(a[0])
    elif c == "pbq":
        pbq()
    elif c == "run":
        run(a[0], a[1:])
    elif c == "md":
        md()
    else:
        show([x for x in a if x in ("pre", "old", "full")], [x for x in a if x not in ("pre", "old", "full")])
