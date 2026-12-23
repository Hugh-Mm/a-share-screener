"""“全市场”页总分的检验：现在的加分项有没有用；用哪些条件、怎么组合打分更好。

    python scripts/score_test.py prep      # 算因子，每 5 个交易日取一天，存缓存（COMBO_CACHE 目录）
    python scripts/score_test.py old       # 现在的总分和每个加分项
    python scripts/score_test.py single    # 单个因子
    python scripts/score_test.py detail    # 选定方案的细查
    python scripts/score_test.py inside    # 在静水回踩自己的信号里有没有用
    python scripts/score_test.py verify    # 和实盘代码 screener/score.py 核对
    python scripts/score_test.py search    # 全部搭配：只用训练期挑，再看验证期；逐年滚动
股票池：和网页"通过基础过滤"一样。收益：第二天开盘买、拿 H 个交易日，减去当天股票池平均。
训练期 2017–2022，验证期 2023 至今。收益互相重叠，t 值用 Newey-West 修正。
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
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
BASE = Path(os.environ.get("COMBO_CACHE", tempfile.gettempdir()))
CACHE = BASE / "score_cache.pkl"
STEP, HS = 5, (5, 20, 60)
SPLIT = pd.Timestamp("2023-01-01")
np.seterr(all="ignore")
G = {}


def prep():
    from factor_test import build_factors
    from screener import fundpanel, store, strategy
    t0 = time.time()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    w = strategy.to_wide(store.load_daily("2016-01-01"))
    c, o, h, v = w["close"], w["open"], w["high"], w["volume"]
    codes, d = list(c.columns), c.index
    fac = store.read_meta("factors").set_index("code")["factor"].reindex(codes)
    uni = store.read_meta("universe").set_index("code")["name"]
    idx = store.read_meta("index").set_index("date")["close"].astype(float)
    idx.index = pd.to_datetime(idx.index)
    ind = store.read_meta("industry")
    qfq = c / fac.values
    fund = fundpanel.build(d, codes, qfq, cfg, live=False)
    cf = c.ffill()
    ir = strategy.industry_rank(cf / cf.shift(20) - 1, ind.set_index("code")["industry"])
    res = strategy.compute(w, names=uni, factor=fac, idx_close=idx, cfg=cfg, ind_rank=ir, fund=fund)
    F, _ = build_factors(w, cfg, fac, uni, idx, ind, store.read_meta("shares").set_index("code"))
    F["120日换手率"] = (v * 100 * qfq / fund["float_mv"]).rolling(120, min_periods=60).mean()
    F["一级行业20日强度"] = ir
    F["跑赢大盘"], F["行业强"], F["底背离"], F["旧总分"] = (res[k].astype(float) for k in ("rs_ok", "ind_strong", "div", "score"))
    F["周线向上"] = res["trend"].astype(float)
    F["连亏季数"] = fund["loss_streak"]
    U = res["filt"].fillna(False).astype(bool)
    s0 = int(d.searchsorted(pd.Timestamp("2017-01-01")))
    rows = np.arange(s0, len(d) - 1, STEP)
    lim = np.array([strategy.limit_pct(x, uni.get(x, "")) for x in codes])
    can = o.shift(-1).notna() & (o.shift(-1) < cf * (1 + lim - .003))                 # 第二天开盘买得进
    Y = {H: ((cf.shift(-H) / o.shift(-1) - 1).where(can)).iloc[rows].values.astype(np.float32) for H in HS}
    for H in HS:
        Y[H][rows + H >= len(d)] = np.nan
    pd.to_pickle(dict(dates=d[rows], codes=codes, U=U.iloc[rows].values, Y=Y, F={k: x.iloc[rows].values.astype(np.float32) for k, x in F.items()}), CACHE)
    print(f"{len(rows)} 天，平均每天 {U.iloc[rows].sum(axis=1).mean():.0f} 只，{len(F)} 个因子，{time.time() - t0:.0f}s")


def nw(x, lag):
    """Newey-West t 值。"""
    x = x[np.isfinite(x)]
    e = x - x.mean()
    s = (e @ e) / len(x)
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / len(x)
    return x.mean() / np.sqrt(s / len(x)) if s > 0 else np.nan


def pr(x, U):
    """当天股票池里的百分位（0~1），没有数据的给 0.5。"""
    r = pd.DataFrame(np.where(U, x, np.nan)).rank(axis=1, pct=True).values
    return np.where(U, np.where(np.isfinite(r), r, .5), np.nan).astype(np.float32)


def ev(s, H=20, top=.10):
    """分数 s（越大越好）：每天最高一档、最低一档相对平均的超额，和排名相关系数。"""
    Y = np.where(G["U"], G["Y"][H], np.nan)
    ex = Y - np.nanmean(Y, axis=1, keepdims=True)
    q = pd.DataFrame(np.where(np.isfinite(ex), s, np.nan)).rank(axis=1, pct=True).values
    hi, lo = np.nanmean(np.where(q > 1 - top, ex, np.nan), 1), np.nanmean(np.where(q <= top, ex, np.nan), 1)
    y = pd.DataFrame(ex).rank(axis=1, pct=True).values
    a, b = q - np.nanmean(q, 1, keepdims=True), y - np.nanmean(y, 1, keepdims=True)
    ic = np.nansum(a * b, 1) / np.sqrt(np.nansum(a * a, 1) * np.nansum(b * b, 1))
    return hi, lo, ic, q, ex


def show(name, s, H=20):
    hi, lo, ic, _, _ = ev(s, H)
    d, out = G["dates"], []
    for m in (d < SPLIT, d >= SPLIT):
        out.append(f"IC {np.nanmean(ic[m]):+.3f} 前10% {np.nanmean(hi[m]) * 100:+.2f}%(t{nw(hi[m], H // STEP):+.1f}) 后10% {np.nanmean(lo[m]) * 100:+.2f}%")
    return f"{name:<16} | " + " | ".join(out)


def load():
    K = pd.read_pickle(CACHE)
    G.update(K)


def old():
    load()
    F, U, d = G["F"], G["U"], G["dates"]
    print("每个加分项：满足的股票之后的超额收益（和当天平均比），训练 / 验证")
    for k in ("跑赢大盘", "行业强", "底背离", "周线向上"):
        for H in HS:
            Y = np.where(U, G["Y"][H], np.nan)
            ex = Y - np.nanmean(Y, 1, keepdims=True)
            x = np.nanmean(np.where(F[k] > 0, ex, np.nan), 1)
            print(f"  {k} {H}天  " + " / ".join(f"{np.nanmean(x[m]) * 100:+.2f}% t{nw(x[m], H // STEP):+.1f}" for m in (d < SPLIT, d >= SPLIT)), f" 占比 {np.nanmean(np.where(U, F[k] > 0, np.nan)):.0%}")
    print("按总分分组（20 天）")
    Y = np.where(U, G["Y"][20], np.nan)
    ex = Y - np.nanmean(Y, 1, keepdims=True)
    for v in (0, 1, 2, 3):
        x = np.nanmean(np.where(F["旧总分"] == v, ex, np.nan), 1)
        print(f"  {v} 分  " + " / ".join(f"{np.nanmean(x[m]) * 100:+.2f}%" for m in (d < SPLIT, d >= SPLIT)), f" 占比 {np.nanmean(np.where(U, F['旧总分'] == v, np.nan)):.1%}")
    print(show("旧总分", F["旧总分"]))


def single():
    load()
    with mp.get_context("fork").Pool(4) as p:
        for r in p.starmap(one, [(k, sg) for k in G["F"] if k not in ("旧总分", "行业强", "跑赢大盘") for sg in (1, -1)]):
            if r:
                print(r)


def one(k, sg):
    s = pr(sg * G["F"][k], G["U"])
    ic = ev(s)[2]
    return show(("高 " if sg > 0 else "低 ") + k, s) if np.nanmean(ic[G["dates"] < SPLIT]) > 0 else None


# ---------------------------------------------------------------- 搜索：等权相加百分位
CAND = {"低波动": ("20日波动率", -1), "没有暴涨": ("20日最大单日涨幅", -1), "低换手20": ("20日换手率", -1), "低换手120": ("120日换手率", -1), "成交额小": ("20日成交额", -1),
        "20日跌得多": ("20日涨幅（短期反转）", -1), "60日跌得多": ("60日涨幅", -1), "周RSI低": ("周RSI", -1), "离20日线低": ("离20日线距离", -1), "放量下跌": ("上涨日量/下跌日量", -1),
        "低PB": ("账面市值比 BP（1/PB）", 1), "低PE": ("盈利收益率 EP（1/PE）", 1), "扣非改善": ("扣非同比变化/市值", 1), "营收增长": ("营收同比增长", 1), "ROE高": ("ROE（近4季）", 1), "行业弱": ("一级行业20日强度", -1)}


def _s(ks):
    """某个搭配：每天前 10%、后 10% 的超额。"""
    s = sum(G["Z"][k] for k in ks)
    return ks, _top(s), _top(-s)


def _top(s):
    n, kk = G["n"], G["k"]
    s = np.where(G["ok"], s, -99)
    o = np.argpartition(-s, G["kmax"], axis=1)[:, :G["kmax"]]
    ov = np.take_along_axis(s, o, 1)
    ex = np.take_along_axis(G["ex"], o, 1)
    q = np.argsort(-ov, axis=1, kind="stable")
    cs = np.cumsum(np.take_along_axis(ex, q, 1), 1)
    return cs[np.arange(len(n)), kk - 1] / kk


def search():
    load()
    t0 = time.time()
    U, d = G["U"], G["dates"]
    Y = np.where(U, G["Y"][20], np.nan)
    good = np.isfinite(Y).sum(1) > 200
    ex = Y - np.nanmean(Y, 1, keepdims=True)
    Z = {k: pr(sg * G["F"][f], U) for k, (f, sg) in CAND.items()}
    ok = np.isfinite(ex)
    m = int(ok.sum(1).max())
    od = np.argsort(~ok, axis=1, kind="stable")[:, :m]                          # 把有效股票挪到左边，省内存和时间
    tk = lambda x: np.take_along_axis(x, od, 1)[good]  # noqa: E731
    G.update(ok=tk(ok), ex=np.nan_to_num(tk(ex)).astype(np.float32), Z={k: np.nan_to_num(tk(z)).astype(np.float32) for k, z in Z.items()})
    G["n"] = G["ok"].sum(1)
    G["k"] = np.maximum(1, (G["n"] * .1).astype(int))
    G["kmax"] = int(G["k"].max()) + 1
    dd = d[good]
    jobs = [c for r in range(1, 7) for c in itertools.combinations(CAND, r)]
    with mp.get_context("fork").Pool(4) as p:
        R = p.map(_s, jobs, chunksize=40)
    pd.to_pickle(dict(jobs=jobs, X=np.array([r[1] for r in R]), L=np.array([r[2] for r in R]), dates=dd), BASE / "score_search.pkl")
    print(f"{len(jobs)} 种搭配，{len(dd)} 天，{time.time() - t0:.0f}s")
    report()


def report():
    K = pd.read_pickle(BASE / "score_search.pkl")
    print("\n======== 看最高一档（前 10%）")
    rank(K["jobs"], K["X"], K["dates"])
    print("\n======== 看高分减低分（前 10% − 后 10%）")
    rank(K["jobs"], K["X"] - K["L"], K["dates"])


def rank(jobs, X, d):
    tr, va = d < SPLIT - pd.Timedelta(days=30), d >= SPLIT
    mt, mv = X[:, tr].mean(1), X[:, va].mean(1)
    sh = X[:, tr].mean(1) / X[:, tr].std(1)
    f = lambda i: f"{'+'.join(jobs[i])}：训 {mt[i] * 100:+.2f}% t{nw(X[i, tr], 4):+.1f} 验 {mv[i] * 100:+.2f}% t{nw(X[i, va], 4):+.1f}"  # noqa: E731
    for lab, key in (("训练期平均超额最高", mt), ("训练期最稳（平均÷波动）", sh)):
        o = np.argsort(-key)
        print("\n" + lab)
        for i in o[:8]:
            print("  ", f(i))
        t = o[:100]
        c = pd.Series([k for i in t for k in jobs[i]]).value_counts()
        print("   前 100 名里各条件出现次数：", c.to_dict())
        print(f"   前 100 名验证期平均 {mv[t].mean() * 100:+.2f}%，全部搭配平均 {mv.mean() * 100:+.2f}%；训练和验证的名次相关 {pd.Series(key).rank().corr(pd.Series(mv).rank()):+.2f}")
        yr, pk = [], []
        for y in range(2020, 2027):
            a = d < pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=30)
            b = d.year == y
            z = X[:, a].mean(1) if key is mt else X[:, a].mean(1) / X[:, a].std(1)
            i = int(z.argmax())
            yr.append(X[i, b].mean())
            pk.append(f"{y} {'+'.join(jobs[i])} {yr[-1] * 100:+.2f}%")
        print(f"   逐年滚动（每年只用以前的数据挑第一名）平均 {np.mean(yr) * 100:+.2f}%/20天\n     " + "\n     ".join(pk))
    o = np.argsort(-X.mean(1))
    print("\n全程平均最高（只供参考）")
    for i in o[:5]:
        print("  ", f(i))


def verify():
    """实盘代码 screener/score.py 和这里用的因子、分数是否一致（抽 6 天）。"""
    from screener import fundpanel, score, store, strategy
    load()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    w = strategy.to_wide(store.load_daily("2023-06-01"))
    c = w["close"].reindex(columns=G["codes"])
    w = {k: x.reindex(columns=G["codes"]) for k, x in w.items()}
    qfq = c / store.read_meta("factors").set_index("code")["factor"].reindex(G["codes"]).values
    F = score.factors(w, qfq, fundpanel.build(c.index, G["codes"], qfq, cfg, live=False), cfg)
    Z = {k: pr(sg * G["F"][f], G["U"]) for k, (f, sg) in CAND.items()}
    S, U = sum(Z[k] for k in PICK) * 20, pd.DataFrame(G["U"], index=G["dates"], columns=G["codes"])
    for i in np.linspace(int(G["dates"].searchsorted(pd.Timestamp("2024-01-01"))), len(G["dates"]) - 1, 6).astype(int):
        t = score.score(F, U, G["dates"][i])["total"].reindex(G["codes"]).values
        gap = np.nanmax(np.abs(t - S[i]))
        print(G["dates"][i].date(), f"{np.isfinite(t).sum()} 只，最大相差 {gap:.4f} 分")
        assert gap < .05 and (np.isfinite(t) == np.isfinite(S[i])).all()


# ---------------------------------------------------------------- 选定方案的细查
PICK = ("低换手20", "成交额小", "离20日线低", "扣非改善", "营收增长")


def detail():
    from factor_portfolio import simulate
    load()
    U, d = G["U"], G["dates"]
    tr, va = d < SPLIT, d >= SPLIT
    Z = {k: pr(sg * G["F"][f], U) for k, (f, sg) in CAND.items()}
    S = sum(Z[k] for k in PICK) * 20
    print("分数分布（全部日子）", {q: round(float(np.nanpercentile(S, q)), 0) for q in (1, 10, 25, 50, 75, 90, 99)})
    for H in HS:
        print(show(f"新总分 {H}天", S, H))
        print(show(f"旧总分 {H}天", G["F"]["旧总分"], H))
    _, _, _, q, ex = ev(S)
    print("十分组超额（20 天，从最低分到最高分），训练 / 验证")
    for k in range(10):
        x = np.nanmean(np.where((q > k / 10) & (q <= (k + 1) / 10), ex, np.nan), 1)
        print(f"  第 {k + 1} 组 {np.nanmean(x[tr]) * 100:+.2f}% / {np.nanmean(x[va]) * 100:+.2f}%  全程 {np.nanmean(x) * 100:+.2f}%")
    print("按固定分数段（20 天）")
    for lo, hi in ((0, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 101)):
        m = (S >= lo) & (S < hi)
        x = np.nanmean(np.where(m, ex, np.nan), 1)
        print(f"  {lo}~{hi} 分 {np.nanmean(x[tr]) * 100:+.2f}% / {np.nanmean(x[va]) * 100:+.2f}%  占比 {np.nanmean(np.where(U, m, np.nan)):.0%}")
    hi, lo, ic, _, _ = ev(S)
    print("逐年 前10% / 后10%：", "  ".join(f"{y} {np.nanmean(hi[d.year == y]) * 100:+.2f}/{np.nanmean(lo[d.year == y]) * 100:+.2f}" for y in range(2017, 2027)))
    print("去掉一项 / 加上一项（高分减低分，训练 / 验证）")
    f = lambda s: (lambda r: f"{np.nanmean((r[0] - r[1])[tr]) * 100:+.2f}% / {np.nanmean((r[0] - r[1])[va]) * 100:+.2f}%  前10% {np.nanmean(r[0][tr]) * 100:+.2f}% / {np.nanmean(r[0][va]) * 100:+.2f}%")(ev(s))  # noqa: E731
    print("  现方案", f(S))
    for k in PICK:
        print("  去掉", k, f(sum(Z[x] for x in PICK if x != k)))
    for k in CAND:
        if k not in PICK:
            print("  加上", k, f(S / 20 + Z[k]))
    print("只看某一类股票时还有没有用（类内重新排名）")
    amt, fmv, al = G["F"]["20日成交额"], G["F"]["流通市值"], G["U"].copy()
    for n, m in (("成交额 ≥ 1 亿", amt >= 1e8), ("成交额 < 1 亿", amt < 1e8), ("流通市值 ≥ 100 亿", fmv >= 1e10), ("流通市值 < 50 亿", fmv < 5e9)):
        G["U"] = al & m
        print(f"  {n}（每天 {G['U'].sum(1).mean():.0f} 只）", f(np.where(G["U"], S, np.nan)))
    G["U"] = al
    D = pd.read_pickle(BASE / "best.pkl")["D"]
    pos = D["dates"].get_indexer(d)
    s0 = D["start_i"]
    from anchor_vs_js import stats
    print("真买的话（每 20 个交易日换一次，跌出前 3 倍名次才卖，扣成本；4 个起始周取平均）")
    for n, sc in (("新总分", S), ("旧总分", G["F"]["旧总分"] + np.random.default_rng(0).random(S.shape) * .01)):
        for N in (5, 20, 50):
            r = []
            for off in range(4):
                ii = np.arange(off, len(d) - 1, 4)
                cv, tn = simulate(D["O"], D["C"], D["H"], D["lim"], pd.DataFrame(np.where(U, sc, np.nan)[ii]), pos[ii], N, 3, D["bc"], s0)
                r.append(stats(pd.Series(cv, index=D["dates"][s0:])) | {"tn": tn / 9.97})
            z = pd.DataFrame(r).mean()
            print(f"  {n} 前 {N} 只：年化 {z.cagr:+.1%}（训 {z.train:+.1%} / 验 {z.valid:+.1%}）回撤 {z.mdd:.0%} 夏普 {z.sharpe:.2f} 年换手 {z.tn:.1f}")


def inside():
    """在静水回踩自己的信号里，总分高低有没有区别（只看，不改策略）。"""
    import backtest as bt
    import best_grid as bg
    from screener import fundpanel, score, store, strategy
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    K = pd.read_pickle(BASE / "best.pkl")
    D, codes, d, U = K["D"], list(K["codes"]), K["D"]["dates"], K["filt"]
    s0, C, O = D["start_i"], D["C"], D["O"]
    J = U & (K["rp"] <= .10)
    for k in bg.COND:
        if k != "60线":
            J = J & K["comp"][k]
    del K
    w = {k: x.reindex(index=d, columns=codes) for k, x in strategy.to_wide(store.load_daily("2016-01-01")).items()}
    qfq = w["close"] / store.read_meta("factors").set_index("code")["factor"].reindex(codes).values
    F = score.factors(w, qfq, fundpanel.build(d, codes, qfq, cfg, live=False), cfg)
    del w, qfq
    S = sum(pr(F[k].values, U) for k in score.PARTS) * score.EACH
    del F
    ti, ji = np.nonzero(J[s0:])
    z = np.zeros_like(C)
    t = pd.DataFrame(bt.simulate_trades([(i + s0, j, 0) for i, j in zip(ti, ji)], codes, (O, D["H"], D["H"], C, z, z, z, z), D["lim"], {"take_profit": .25, "max_hold": 59, "death_cross": False}, D["bc"], d))
    t["s"] = S[d.get_indexer(t["signal"]), t["j"]]
    # 超额：减去股票池里其他股票同一天买、同一天卖的平均收益
    t["ex"] = [r.ret - np.nanmean((C[r.exit_i] / O[r.entry_i])[U[r.entry_i - 1]] - 1) for r in t.itertuples()]
    print(f"静水回踩 {len(t)} 笔，分数中位 {t.s.median():.0f}")
    for n, m in (("训练", t.signal < SPLIT), ("验证", t.signal >= SPLIT), ("全程", t.signal > pd.Timestamp("2000"))):
        x = t[m]
        print(" ", n, "  ".join(f"{a}~{b}分 {len(q)}笔 {q.ret.mean():+.1%} 超额{q.ex.mean():+.1%}" for a, b in ((0, 40), (40, 50), (50, 60), (60, 101)) for q in [x[(x.s >= a) & (x.s < b)]] if len(q)),
              f" 分数和超额的名次相关 {x.s.rank().corr(x.ex.rank()):+.3f}")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
