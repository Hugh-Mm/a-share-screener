"""静水回踩优化清单：去掉 60 日线条件、加亏损限制、给信号打分"少而精"。

    python scripts/js_opt.py prep     # 建缓存（约 1.5 分钟）
    python scripts/js_opt.py trade    # 每笔层面：胜率、每笔收益
    python scripts/js_opt.py account  # 5 只小账户
达标标准（先写在 ROADMAP 里，再跑）：训练期和验证期的胜率、每笔收益都比现在高，且 5 只账户年化不降、最大回撤不变大。
打分的方向、入选门槛都只用训练期（2017–2022）的信号决定；验证期（2023 至今）只用来核对。
每笔 = 信号次日开盘买，收盘涨 ≥ 20% 或满 60 个交易日卖，扣 0.35%。缓存目录 COMBO_CACHE。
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

CACHE = Path(os.environ.get("COMBO_CACHE", tempfile.gettempdir())) / "js_opt.pkl"
np.seterr(all="ignore")
COST = 0.0035
RUNS = 200


def P(x, nd=2):
    return "-" if not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def prep():
    from screener import fundpanel, store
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
    base = res["filt"].fillna(False).values.astype(bool) & D["pool"]
    comp = {k: x.fillna(False).values.astype(bool) for k, x in comp.items()}
    full, no60 = base.copy(), base.copy()
    for k, x in comp.items():
        full &= x
        if k != "60线":
            no60 &= x
    assert (full == D["a2"]).all(), "自算的信号和程序不一致"
    # 特征：都换算成因子池内的百分位
    fund = D["fund"]
    sh = store.read_meta("shares").set_index("code").reindex(codes)
    fac = store.read_meta("factors").set_index("code")["factor"].reindex(codes).values
    qfq = c / fac
    tmv = qfq.ffill() * sh.total_shares.values
    turn = v * 100 * qfq / fund["float_mv"]
    F = c.ffill()
    fin = fundpanel._read("fin_q").sort_values(["code", "period"]).copy()
    fin["avail"] = fin.period.map(fundpanel.avail_date)
    g = fin.groupby("code")
    fin["ttm"] = g.np_q.rolling(4).sum().values
    fin["yoy"] = fin.dedt_q - g.dedt_q.shift(4)
    A = lambda k: fundpanel._asof_wide(fin.dropna(subset=[k]), k, dates, codes)  # noqa: E731
    ttm, yoy = A("ttm"), A("yoy")
    y = turn.where(v > 0)
    m1, m2 = c.rolling(20, min_periods=15).mean(), y.rolling(20, min_periods=15).mean()
    corr = ((c * y).rolling(20, min_periods=15).mean() - m1 * m2) / (c.rolling(20, min_periods=15).std(ddof=0) * y.rolling(20, min_periods=15).std(ddof=0))
    fx = {"因子池名次": pd.DataFrame(D["rank_n"], index=dates, columns=codes), "量价相关": corr, "成交额": res["amt20"], "扣非改善": yoy / tmv, "盈利收益率": ttm / tmv,
          "流通市值": fund["float_mv"], "缩量程度": shrink, "回踩深度": F / h.rolling(20, min_periods=10).max() - 1, "离20周线": F / res["ma_w"] - 1,
          "20日涨幅": F / F.shift(20) - 1, "60日涨幅": F / F.shift(60) - 1, "当天涨幅": c / pc_ - 1, "量比大小": v / res["vol_ma"]}
    pool = D["pool"]
    X = {k: x.where(pool).rank(axis=1, pct=True).values.astype(np.float32) for k, x in fx.items()}
    O, C, lim = D["O"], D["C"], D["lim"]
    n, m = C.shape
    op = np.full((n, m), np.nan)
    op[:-1] = O[1:]
    op = np.where(op < C * (1 + lim - 0.003), op, np.nan)
    any_ = full | no60
    ti, ji = np.nonzero(any_)
    R = np.full((n, m), np.nan)
    for t, j in zip(ti, ji):
        if t + 60 < n and np.isfinite(op[t, j]):
            p = C[t + 1:t + 61, j] / op[t, j] - 1
            q = np.flatnonzero(p >= sa.TP)
            R[t, j] = p[q[0] if len(q) else -1] - COST
    loss = (fund["loss_streak"].values >= 2) | ~(ttm.values > 0)
    pd.to_pickle(dict(D={k: D[k] for k in ("dates", "O", "C", "H", "lim", "rank_n", "is_last", "bc", "start_i")}, full=full, no60=no60, X=X, R=R, loss2=fund["loss_streak"].values >= 2,
                      loss=loss, codes=codes), CACHE)
    print(f"现在的信号 {full[D['start_i']:].sum()} 个，去掉 60 日线 {no60[D['start_i']:].sum()} 个  {time.time() - t0:.0f}s")


def load():
    K = pd.read_pickle(CACHE)
    K["s0"], K["sp"] = K["D"]["start_i"], int(K["D"]["dates"].searchsorted(pd.Timestamp(sa.VALID[0])))
    return K


def met(K, S):
    """训练 / 验证：笔数、每笔平均、胜率；按季度整块重抽样给出每笔平均的 95% 区间。"""
    o = []
    for a, b in ((K["s0"], K["sp"]), (K["sp"], len(S))):
        t, j = np.nonzero(S[a:b])
        y = K["R"][t + a, j]
        q = np.isfinite(y)
        o.append((y[q], t[q] + a))
    return o


def line(o):
    return " / ".join(f"{len(y)}笔 {P(y.mean())} 胜{(y > 0).mean():.0%}" if len(y) else "0笔" for y, _ in o)


def scored(K, base):
    """方向由训练期信号决定：和每笔收益的相关为正就越大越好。返回 {特征: 0~1 分数矩阵}、方向表。"""
    t, j = np.nonzero(base[K["s0"]:K["sp"]])
    t = t + K["s0"]
    y = K["R"][t, j]
    q = np.isfinite(y)
    t, j, y = t[q], j[q], y[q]
    ry = pd.Series(y).rank()
    Z, info = {}, {}
    tv, jv = np.nonzero(base[K["sp"]:])
    tv = tv + K["sp"]
    yv = K["R"][tv, jv]
    qv = np.isfinite(yv)
    for k, x in K["X"].items():
        ic = pd.Series(x[t, j]).rank().corr(ry)
        icv = pd.Series(x[tv[qv], jv[qv]]).rank().corr(pd.Series(yv[qv]).rank())
        z = x if ic > 0 else 1 - x
        Z[k] = np.where(np.isfinite(z), z, 0.5)
        info[k] = (ic, icv)
    return Z, info


def keep(K, base, s, frac):
    """只留分数在训练期信号里排前 frac 的（门槛固定，验证期沿用）。"""
    t, j = np.nonzero(base[K["s0"]:K["sp"]])
    th = np.quantile(s[t + K["s0"], j], 1 - frac)
    return base & (s >= th)


def variants(K):
    b0, b1 = K["full"], K["no60"]
    return {"现在的规则": b0, "去掉 60 日线": b1, "+ 不连亏 2 季": b0 & ~K["loss2"], "+ 不连亏 2 季且近 4 季盈利": b0 & ~K["loss"],
            "去掉 60 日线 + 不连亏 2 季": b1 & ~K["loss2"], "去掉 60 日线 + 不连亏 2 季且近 4 季盈利": b1 & ~K["loss"]}


def trade():
    K = load()
    V = variants(K)
    print("一、清单里的两条改动（每笔，训练 / 验证）")
    for k, S in V.items():
        print(f"{k} | {line(met(K, S))}")
    for lab in ("现在的规则", "去掉 60 日线"):
        base = V[lab]
        o0 = met(K, base)
        Z, info = scored(K, base)
        print(f"\n二、给信号打分（基础：{lab}）\n单项：和每笔收益的相关 训 / 验（方向按训练期）；只留最好一半后的每笔")
        for k, (a, b) in info.items():
            print(f"{k}（{'大' if a > 0 else '小'}更好） | {a:+.3f} / {b:+.3f}{' ✗ 反了' if a * b < 0 else ''} | {line(met(K, keep(K, base, Z[k], .5)))}")
        rows = []
        for q in (1, 2, 3):
            for cmb in itertools.combinations(Z, q):
                s = sum(Z[k] for k in cmb)
                for fr in (.5, .33):
                    (y1, _), (y2, _) = met(K, keep(K, base, s, fr))
                    rows.append((" + ".join(cmb), fr, len(y1), y1.mean(), (y1 > 0).mean(), y1.mean() / y1.std() * len(y1) ** .5, len(y2), y2.mean(), (y2 > 0).mean()))
        T = pd.DataFrame(rows, columns="组合 留 训笔 训均 训胜 训t 验笔 验均 验胜".split())
        a, b = o0[0][0], o0[1][0]
        rg, rnd = np.random.default_rng(0), []
        for _ in range(3000):
            z = b[rg.random(len(b)) < .5]
            rnd.append(z.mean() > b.mean() and (z > 0).mean() > (b > 0).mean())
        rnd = np.mean(rnd)
        good = (T.训均 > a.mean()) & (T.训胜 > (a > 0).mean())
        vok = (T.验均 > b.mean()) & (T.验胜 > (b > 0).mean())
        print(f"组合 {len(T)} 种：训练期两项都更高 {good.mean():.0%}；这些里面验证期也都更高 {vok[good].mean():.0%}（随机挑一半信号时 {rnd:.0%}）；训练 / 验证每笔排名相关 {T.训均.rank().corr(T.验均.rank()):+.2f}")
        T = T.sort_values("训t", ascending=False)
        for x in T.head(8).itertuples():
            print(f"  {x.组合} 留{x.留:.0%} | {x.训笔}笔 {P(x.训均)} 胜{x.训胜:.0%} / {x.验笔}笔 {P(x.验均)} 胜{x.验胜:.0%}")
        for k in (10, 50):
            print(f"  训练前 {k} 名：训练 {P(T.head(k).训均.mean())} → 验证 {P(T.head(k).验均.mean())}（不打分 {P(b.mean())}）")
        T.to_pickle(CACHE.with_name(f"js_score_{lab[:2]}.pkl"))


def account():
    from anchor_vs_js import stats
    t0 = time.time()
    K = load()
    V = variants(K)
    b0, b1 = V["现在的规则"], V["去掉 60 日线"]
    Z, _ = scored(K, b0)
    wk = Z["离20周线"]

    def daily_best(b, s, k):
        z = np.where(b, s, -np.inf)
        th = -np.partition(-z, k - 1, axis=1)[:, k - 1:k]
        return b & (z >= th)
    V |= {"打分：离 20 周线，留 67%": keep(K, b0, wk, .67), "打分：离 20 周线，留 50%": keep(K, b0, wk, .5), "打分：离 20 周线，留 33%": keep(K, b0, wk, .33),
          "打分：离 20 周线，留 50%，去掉 60 日线": keep(K, b1, wk, .5), "打分：离 20 周线，留 50%，不连亏且盈利": keep(K, b0, wk, .5) & ~K["loss"],
          "打分：离 20 周线 + 量比（训练第一名），留 50%": keep(K, b0, wk + Z["量比大小"], .5),
          "打分：离 20 周线 + 因子池名次 + 回踩深度，留 50%": keep(K, b0, wk + Z["因子池名次"] + Z["回踩深度"], .5),
          "排序：每天只取离 20 周线最高的 1 个": daily_best(b0, wk, 1), "排序：每天只取离 20 周线最高的 2 个": daily_best(b0, wk, 2)}
    sa.G.update(K["D"])
    for k, S in V.items():
        sa.G[k] = S
    rg = np.random.default_rng(1)
    for i in range(8):
        sa.G[f"r{i}"] = b0 & (rg.random(b0.shape) < .5)
    sd = K["D"]["dates"][K["s0"]:]
    jobs = [(k, 5, i) for k in V for i in range(100)] + [(f"r{i}", 5, q) for i in range(8) for q in range(12)]
    with mp.get_context("fork").Pool(4) as p:
        rs = p.map(sa.run_one, jobs, chunksize=20)
    Q = pd.DataFrame([dict(k=j[0], nt=r[1], ex=r[2], **stats(pd.Series(r[0], index=sd))) for j, r in zip(jobs, rs)])
    ref = Q[Q.k == "现在的规则"].median(numeric_only=True)
    m0 = met(K, b0)
    print("5 只小账户（随机挑股 100 次，中位；括号是差运气 10%）")
    for k, S in V.items():
        g = Q[Q.k == k]
        q = g.median(numeric_only=True)
        o = met(K, S)
        c = [all(o[i][0].mean() > m0[i][0].mean() for i in (0, 1)), all((o[i][0] > 0).mean() > (m0[i][0] > 0).mean() for i in (0, 1)),
             q.train >= ref.train and q.valid >= ref.valid, q.mdd >= ref.mdd]
        mark = "基准" if k == "现在的规则" else "达标" if all(c) else "不达标：" + "、".join(n for n, x in zip(("每笔收益", "胜率", "年化", "回撤"), c) if not x)
        print(f"{k} | 训{P(q.train, 1)} 验{P(q.valid, 1)} 全{P(q.cagr, 1)}（{P(g.cagr.quantile(.1), 1)}） 回撤{P(q.mdd, 1)} 夏普{q.sharpe:.2f} 仓位{q.ex:.0%} 每年{q.nt / 10:.0f}笔 | {line(o)} | {mark}")
    z = Q[Q.k.str.match(r"r\d$")].groupby("k").median()
    print(f"对照：随机丢掉一半信号（8 种丢法） | 训{P(z.train.median(), 1)} 验{P(z.valid.median(), 1)} 全{P(z.cagr.median(), 1)}（{P(z.cagr.min(), 1)} ~ {P(z.cagr.max(), 1)}） 回撤{P(z.mdd.median(), 1)}")
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    {"prep": prep, "trade": trade, "account": account}[sys.argv[1]]()
