"""三个策略各自比较全部可用方案，取回测全程年化最高的（用户 2026-12-22 要求：只用回测收益最高的方式）。

    python scripts/best_grid.py prep
    python scripts/best_grid.py js | duli | anchor
只比较实盘能执行的方案；随机挑股的取中位数。全程 2017 至今，同时列出训练期 / 验证期和回撤。用修正后的成交额、换手率。
"""
from __future__ import annotations

import itertools
import multiprocessing as mp
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import small_account as sa  # noqa: E402
from anchor_vs_js import stats  # noqa: E402

BASE = Path(os.environ.get("COMBO_CACHE", tempfile.gettempdir()))
CACHE = BASE / "best.pkl"
np.seterr(all="ignore")
G = {}
COND = ["周线", "碰10", "RSI", "缩量", "60线", "过昨高", "站回5", "量比"]


def P(x, nd=1):
    return "-" if not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def prep():
    from screener import fundpanel
    from screener import indicators as ind
    t0 = time.time()
    D, w, res, cfg = sa.prepare(extra=True)
    dates, codes = D["dates"], list(w["close"].columns)
    a, lb = cfg["strategies"]["A2"], cfg["daily"]["lookback"]
    c, h, l, v = w["close"], w["high"], w["low"], w["volume"]
    pc_ = ind.prev_valid(c)
    ma = lambda k: c.rolling(k, min_periods=k).mean()  # noqa: E731
    ma5, ma10, ma60 = ma(5), ma(10), ma(60)
    rmin = res["rsi"].rolling(lb, min_periods=1).min()
    shrink = (v.rolling(5, min_periods=3).mean() / v.rolling(20, min_periods=10).mean()).shift(1)
    comp = {"周线": res["trend"], "碰10": (l / ma10).rolling(lb, min_periods=1).min() <= 1 + a["touch_tol"],
            "RSI": (rmin >= a["rsi_low"]) & (rmin <= a["rsi_high"]), "缩量": shrink < a["shrink_ratio"],
            "60线": pc_ > ind.prev_valid(ma60) * 0.98, "过昨高": c > ind.prev_valid(h),
            "站回5": (c > ma5) & (pc_ <= ind.prev_valid(ma5)), "量比": v / res["vol_ma"] > a["vol_ratio"]}
    comp = {k: x.fillna(False).values.astype(bool) for k, x in comp.items()}
    fin = fundpanel._read("fin_q").sort_values(["code", "period"]).copy()
    fin["avail"] = fin.period.map(fundpanel.avail_date)
    fin["ttm"] = fin.groupby("code").np_q.rolling(4).sum().values
    ttm = fundpanel._asof_wide(fin.dropna(subset=["ttm"]), "ttm", dates, codes)
    from screener import store
    fac = store.read_meta("factors").set_index("code")["factor"].reindex(codes).values
    qfq = c / fac
    tmv = qfq.ffill() * store.read_meta("shares").set_index("code").total_shares.reindex(codes).values
    turn = v * 100 * qfq / D["fund"]["float_mv"]
    eq = fin.dropna(subset=["equity"])
    bp = fundpanel._asof_wide(eq, "equity", dates, codes) / tmv
    r = c / pc_ - 1
    rn = D["rank_n"]
    f32 = lambda x: x.values.astype(np.float32)  # noqa: E731
    pd.to_pickle(dict(D={k: D[k] for k in ("dates", "O", "C", "H", "lim", "is_last", "bc", "start_i")}, comp=comp, filt=res["filt"].fillna(False).values.astype(bool),
                      rp=(rn / np.nanmax(rn, axis=1, keepdims=True)).astype(np.float32), lossy=(D["fund"]["loss_streak"].values >= 2) | ~(ttm.values > 0),
                      rsi=f32(res["rsi"]), univ=D["univ_df"].values, turn={k: f32(turn.rolling(k, min_periods=max(3, k // 2)).mean()) for k in (10, 20, 60, 120)},
                      vol20=f32(r.rolling(20, min_periods=15).std()), bp=f32(bp), ep=f32(ttm / tmv), fmv=f32(D["fund"]["float_mv"]), codes=codes), CACHE)
    print(f"{time.time() - t0:.0f}s")


def row(q):
    return f"全{P(q['cagr'])} 训{P(q['train'])} 验{P(q['valid'])} 回撤{P(q['mdd'])} 夏普{q['sharpe']:.2f}"


# ---------------------------------------------------------------- 静水回踩
def _js(a):
    key, tp, hold, seeds = a
    d, pct, loss, rs = key
    K = G["K"]
    S = K["filt"] & (K["rp"] <= pct)
    for k in COND:
        if k not in d:
            S = S & K["comp"][k]
    if loss:
        S = S & ~K["lossy"]
    if rs:
        S = S & (K["rsi"] > rs)
    sa.G["S"] = S
    sa.TP, sa.HOLD = tp, hold
    sd = K["D"]["dates"][K["D"]["start_i"]:]
    q = pd.DataFrame([stats(pd.Series(sa.run_one(("S", 5, s))[0], index=sd)) for s in range(seeds)]).median()
    return key, tp, hold, q.to_dict(), int(S[K["D"]["start_i"]:].sum())


def js():
    t0 = time.time()
    K = pd.read_pickle(CACHE)
    for k in ("turn", "vol20", "bp", "ep", "fmv", "univ"):
        K.pop(k)
    G["K"] = K
    sa.G.update(K["D"])
    drops = [()] + [(x,) for x in COND] + list(itertools.combinations(COND, 2))
    keys = list(itertools.product(drops, (.05, .10, .15, .20), (False, True), (0, 45)))
    lab = lambda k: f"去掉[{'、'.join(k[0]) or '无'}] 池子前{k[1]:.0%}{' 不亏损' if k[2] else ''}{' RSI>45' if k[3] else ''}"  # noqa: E731
    with mp.get_context("fork").Pool(4) as p:
        R = p.map(_js, [(k, .20, 60, 15) for k in keys], chunksize=4)
        R.sort(key=lambda x: -x[3]["cagr"])
        print(f"第一步 {len(R)} 种选股（+20% 止盈 / 60 天）  {time.time() - t0:.0f}s")
        for x in R[:12]:
            print(f"  {lab(x[0])}（{x[4]} 个信号）：{row(x[3])}")
        b = next(x for x in R if x[0] == ((), .10, False, 0))
        print("  现在的规则：", row(b[3]), " 名次", R.index(b) + 1)
        jobs = [(x[0], tp, h, 40) for x in R[:12] for tp in (.10, .15, .20, .25, .30, 9.) for h in (20, 40, 60, 90, 120)]
        Q = p.map(_js, jobs, chunksize=2)
        Q.sort(key=lambda x: -x[3]["cagr"])
        print(f"第二步 前 12 名 × 30 种卖法  {time.time() - t0:.0f}s")
        for x in Q[:12]:
            print(f"  {lab(x[0])} | 止盈{'无' if x[1] > 5 else P(x[1], 0)} 最多{x[2]}天（{x[4]} 个信号）：{row(x[3])}")
        F = p.map(_js, [(x[0], x[1], x[2], 200) for x in Q[:6]], chunksize=1)
        F.sort(key=lambda x: -x[3]["cagr"])
        print("第三步 前 6 名各跑 200 次")
        for x in F:
            print(f"  {lab(x[0])} | 止盈{'无' if x[1] > 5 else P(x[1], 0)} 最多{x[2]}天：{row(x[3])}")


# ---------------------------------------------------------------- 压舱石
def _an(a):
    from factor_portfolio import simulate
    fs, win, N, kp, fr, loss = a
    K = G["K"]
    D = K["D"]
    s0, n = D["start_i"], len(D["dates"])
    rb = G["rb"][fr]
    u = K["univ"][rb]
    if loss:
        u = u & ~K["lossy"][rb]
    s = 0
    for f in fs:
        x = {"换手": -K["turn"][win][rb], "低PB": K["bp"][rb], "低PE": K["ep"][rb], "低波动": -K["vol20"][rb], "大市值": K["fmv"][rb]}[f]
        s = s + pd.DataFrame(np.where(u, x, np.nan)).rank(axis=1, pct=True)
    cv, _ = simulate(D["O"], D["C"], D["H"], D["lim"], s, rb, N, kp, D["bc"], s0)
    return a, stats(pd.Series(cv, index=D["dates"][s0:]))


def anchor():
    t0 = time.time()
    K = pd.read_pickle(CACHE)
    for k in ("comp", "filt", "rp", "rsi"):
        K.pop(k)
    G["K"] = K
    D = K["D"]
    s0, n = D["start_i"], len(D["dates"])
    wk = [i for i in range(s0 - 1, n - 1) if D["is_last"][i]]
    G["rb"] = {"每周": wk, "每 2 周": wk[::2], "每 4 周": wk[::4]}
    fs = [("换手",), ("换手", "低PB"), ("换手", "低波动"), ("换手", "低PB", "低波动"), ("换手", "低PE"), ("换手", "大市值"), ("低PB",), ("低PB", "低PE")]
    jobs = [(f, w, N, k, fr, z) for f in fs for w in ((10, 20, 60, 120) if "换手" in f else (20,)) for N in (3, 5, 10, 20) for k in (1.5, 2, 3) for fr in G["rb"] for z in (False, True)]
    with mp.get_context("fork").Pool(4) as p:
        R = p.map(_an, jobs, chunksize=6)
    R.sort(key=lambda x: -x[1]["cagr"])
    lab = lambda a: f"{'+'.join(a[0])} 换手看{a[1]}日 {a[2]}只 跌出前{int(a[2] * a[3])}名才卖 {a[4]}{' 不亏损' if a[5] else ''}"  # noqa: E731
    print(f"{len(R)} 种  {time.time() - t0:.0f}s")
    for x in R[:15]:
        print(f"  {lab(x[0])}：{row(x[1])}")
    for N in (3, 5, 10, 20):
        x = next(x for x in R if x[0][2] == N)
        print(f"  {N} 只里最好：{lab(x[0])}：{row(x[1])}")
    for b in ((("换手",), 20, 20, 2, "每周", False), (("换手",), 20, 5, 3, "每周", False)):
        i = next(i for i, x in enumerate(R) if x[0] == b)
        print(f"  现在：{lab(b)}：{row(R[i][1])} 名次 {i + 1}")
    pd.to_pickle(R, BASE / "best_anchor.pkl")


# ---------------------------------------------------------------- 独立思考
def duli():
    import panic as pn
    import yaml
    from screener import fundpanel, store
    t0 = time.time()
    K = pd.read_pickle(BASE / "short_cache.pkl")
    dates, codes, n = K["dates"], K["codes"], len(K["dates"])
    s0 = int(dates.searchsorted(pd.Timestamp("2017-01-01")))
    U, C = K["U"] & ~K["js"], pd.DataFrame(K["C"].astype(np.float64))
    ndt = K["ndt"]
    m5 = pd.Series(np.log1p(np.nan_to_num(K["mk"]))).rolling(5).sum().values
    use = np.zeros(n, bool)
    use[s0:] = ((ndt >= 30) | (m5 <= -.05))[s0:]
    ts = np.flatnonzero(use)
    fin = fundpanel._read("fin_q").sort_values(["code", "period"]).copy()
    fin["avail"] = fin.period.map(fundpanel.avail_date)
    fin["yoy"] = fin.dedt_q - fin.groupby("code").dedt_q.shift(4)
    yoy = fundpanel._asof_wide(fin.dropna(subset=["yoy"]), "yoy", dates, codes).values[ts]
    fac = store.read_meta("factors").set_index("code")["factor"].reindex(codes).values
    tmv = (C.values[ts] / fac) * store.read_meta("shares").set_index("code").total_shares.reindex(codes).values
    fmv = pd.read_pickle(CACHE)["fmv"][ts]
    d20, d60 = (C / C.shift(20) - 1).values[ts], (C / C.shift(60) - 1).values[ts]
    rk = lambda x: pd.DataFrame(np.where(U[ts], x, np.nan)).rank(axis=1, pct=True).fillna(.5).values  # noqa: E731
    im = K["ind"]
    ri = d20.copy()
    for g in np.unique(im):
        q = im == g
        ri[:, q] -= np.nanmean(np.where(K["Ucnt"][ts][:, q], d20[:, q], np.nan), 1, keepdims=True)
    X = {"业绩改善": rk(yoy / tmv), "20日跌幅": 1 - rk(d20), "60日跌幅": 1 - rk(d60), "行业内20日跌幅": 1 - rk(ri), "小市值": 1 - rk(fmv), "离60日低点近": 1 - rk(K["fx"]["离60日低点"][ts]),
         "低成交": 1 - rk(K["fx"]["今日成交额"][ts])}
    sets = [c for q in (1, 2, 3) for c in itertools.combinations(X, q) if "业绩改善" in c or "60日跌幅" in c]
    bc = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["backtest"]
    pools, info = {}, {}
    for c in sets:
        s = sum(X[k] for k in c)
        for hot, loss, blue in itertools.product((0, 1), repeat=3):
            u = U[ts]
            if hot:
                u = u & ~K["hot"][ts]
            if loss:
                u = u & ~K["lossy"][ts]
            if blue:
                u = u & ~K["blue"][ts]
            z = np.where(u, s, -np.inf)
            o = np.argsort(-z, axis=1, kind="stable")[:, :20]
            info[(c, hot, loss, blue)] = o
    pn.G.update(O=K["O"], C=K["C"], H=K["H"], L=K["L"], T=K["T"] & np.isfinite(K["O"]), LIM=K["LIM"], s0=s0, bc=bc)
    G.update(info=info, ts=ts, shape=K["C"].shape, ind=im, sig={"跌停≥30": ndt >= 30, "跌停≥50": ndt >= 50, "跌停≥80": ndt >= 80, "跌停≥100": ndt >= 100, "跌停≥50或5日跌≥5%": (ndt >= 50) | (m5 <= -.05)}, sd=dates[s0:])
    lab = lambda k: f"{'+'.join(k[0])}{' 排热门' if k[1] else ''}{' 不亏损' if k[2] else ''}{' 去蓝筹' if k[3] else ''}"  # noqa: E731
    with mp.get_context("fork").Pool(4) as p:
        R = p.map(_dl, [(k, "跌停≥50", 10, None, "前20随机5", 25) for k in info], chunksize=4)
        R.sort(key=lambda x: -x[1]["cagr"])
        print(f"第一步 {len(R)} 种选股  {time.time() - t0:.0f}s")
        for x in R[:10]:
            print(f"  {lab(x[0][0])}：{row(x[1])}")
        b = (("业绩改善", "20日跌幅", "60日跌幅"), 1, 1, 1)
        i = next(i for i, x in enumerate(R) if x[0][0] == b)
        print("  现在的选股：", row(R[i][1]), "名次", i + 1)
        jobs = [(x[0][0], s, h, tp, "前20随机5", 25) for x in R[:10] for s in G["sig"] for h in (5, 10, 15, 20) for tp in (None, .10, .15, .20)]
        Q = p.map(_dl, jobs, chunksize=4)
        Q.sort(key=lambda x: -x[1]["cagr"])
        print(f"第二步 前 10 名 × 时机 × 卖法 {len(Q)} 种  {time.time() - t0:.0f}s")
        show = lambda x: f"  {lab(x[0][0])} | {x[0][1]} | 拿{x[0][2]}天 止盈{'无' if not x[0][3] else P(x[0][3], 0)} | {x[0][4]}：{row(x[1])}"  # noqa: E731
        for x in Q[:12]:
            print(show(x))
        F = p.map(_dl, [(*x[0][:4], m, 200 if "随机" in m else 1) for x in Q[:8] for m in ("前20随机5", "前10随机5", "前5名", "每行业1只取5")], chunksize=1)
        F.sort(key=lambda x: -x[1]["cagr"])
        print("第三步 前 8 名 × 挑法")
        for x in F[:14]:
            print(show(x))
        z = _dl((b, "跌停≥50", 10, None, "每行业1只取5", 1))
        print("  现在的规则：", row(z[1]))


def _dl(a):
    import panic as pn
    k, s, h, tp, mode, seeds = a
    M = np.zeros(G["shape"], bool)
    o = G["info"][k]
    if mode == "每行业1只取5":
        for i, t in enumerate(G["ts"]):
            f = list(pd.Series(o[i]).groupby(G["ind"][o[i]], sort=False).first())
            M[t, (f + [x for x in o[i] if x not in f])[:5]] = True
    else:
        M[G["ts"][:, None], o[:, :{"前20随机5": 20, "前10随机5": 10, "前5名": 5}[mode]]] = True
    pn.G["pools"] = {"m": M}
    pn.G["sig"] = G["sig"][s]
    q = pd.DataFrame([stats(pd.Series(pn.account(("m", h, None, tp, "one", x))[0], index=G["sd"])) for x in range(seeds)]).median()
    return a, q.to_dict()


if __name__ == "__main__":
    globals()[sys.argv[1]]()
