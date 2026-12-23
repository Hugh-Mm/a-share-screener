"""书里反复提到、我们以前没单独看过的几件事，用现有回测数据量一量（只研究，不改规则）。

    python scripts/book_test.py cash      # 平均有多少钱闲着、闲钱放货币基金 / 逆回购值多少；三个策略最惨的日子会不会撞在一起
    python scripts/book_test.py risk      # 单只股票最惨亏多少、连亏几次、凯利仓位
    python scripts/book_test.py open      # A 股隔夜为负：开盘卖和收盘卖差多少
    python scripts/book_test.py basket / chase / late
第二个参数 full（默认，2017 年起、含退市股、不偷看以后谁会 ST）或 old（2011–2016 样本外），数据见 oos_test.py。
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
import yaml

import backtest_main as bm
import small_account as sa
from anchor_vs_js import stats

P = lambda x, n=1: f"{x * 100:+.{n}f}%"  # noqa: E731


def load():
    x = pd.read_pickle(bm.BASE / "curves.pkl")
    return x["d"], x["js"], x["an"], x["dl"], .88                       # 静水平均仓位 88%


def cash():
    d, js, an, dl, ex = load()
    R = lambda c: np.r_[0, np.asarray(c, float)[1:] / np.asarray(c, float)[:-1] - 1]  # noqa: E731
    rd = R(dl)
    dl_ex = float((np.abs(rd) > 1e-12).mean())                       # 独立思考不是满仓就是空仓
    print(f"平均仓位：静水 {ex:.0%}，独立思考 {dl_ex:.0%}，压舱石 100%；三策略组合约 {(ex + dl_ex + 1) / 3:.0%}，两策略约 {(dl_ex + 1) / 2:.0%}")
    mid = lambda cs: cs[int(np.argsort([c[-1] for c in cs])[len(cs) // 2])]  # noqa: E731
    base3, base2 = bm.combo(d, js, dl, an), bm.combo(d, None, dl, an)
    for y in (.01, .015, .02):
        dl2 = np.cumprod(1 + np.where(np.abs(rd) > 1e-12, rd, y / 244))
        js2 = [np.cumprod(1 + R(c) + (1 - ex) * y / 244) for c in js]
        f = lambda cv: pd.DataFrame([stats(pd.Series(c, index=d)) for c in cv]).median()  # noqa: E731
        a, b, a0, b0 = f(bm.combo(d, js2, dl2, an)), f(bm.combo(d, None, dl2, an)), f(base3), f(base2)
        print(f"闲钱年息 {y:.1%}：三策略 {P(a0['cagr'], 2)} → {P(a['cagr'], 2)}；两策略 {P(b0['cagr'], 2)} → {P(b['cagr'], 2)}；独立思考自己 {P(stats(pd.Series(dl, index=d))['cagr'], 2)} → {P(stats(pd.Series(dl2, index=d))['cagr'], 2)}")
    # 最惨的日子会不会撞在一起
    X = pd.DataFrame({"静水": R(mid(js)), "独立": rd, "压舱": R(an[0])}, index=d)
    print("平时相关：\n", X.corr().round(2).to_string())
    W = (1 + X).resample("W-FRI").prod() - 1
    mk = W.mean(axis=1)
    bad = W[mk <= mk.quantile(.05)]
    print("组合最惨的 5% 的周里，平均各跌：", (bad.mean() * 100).round(1).to_dict(), " 三个同时跌的比例", f"{(bad < 0).all(axis=1).mean():.0%}", "周相关", W.corr().round(2).values[np.triu_indices(3, 1)].tolist())
    c3 = pd.Series(base3[len(base3) // 2], index=d)
    dd = c3 / c3.cummax() - 1
    under = (dd < -1e-9).astype(int)
    run = under.groupby((under == 0).cumsum()).sum().max()
    print(f"三策略组合：最大回撤 {P(dd.min())}，最长 {run} 个交易日没创新高；最惨一天 {P(c3.pct_change().min())}；最惨一个月 {P((c3.resample('ME').last().pct_change()).min())}")
    for m in (6, 12, 24, 36):
        k = int(m * 244 / 12)
        r = (c3 / c3.shift(k) - 1).dropna()
        print(f"  任意一天进场拿 {m} 个月：亏钱的概率 {(r < 0).mean():.0%}，最差 {P(r.min())}，中位 {P(r.median())}")


def risk():
    import json
    import backtest as bt
    import best_grid as bg
    K = pd.read_pickle(bm.BASE / "best.pkl")
    D = K["D"]
    s0, dates = D["start_i"], D["dates"]
    S = K["filt"] & (K["rp"] <= .10)
    for k in bg.COND:
        if k != "60线":
            S = S & K["comp"][k]
    ti, ji = np.nonzero(S[s0:])
    z = np.zeros_like(D["C"])
    tr = pd.DataFrame(bt.simulate_trades([(t + s0, j, 0) for t, j in zip(ti, ji)], list(K["codes"]), (D["O"], D["H"], D["H"], D["C"], z, z, z, z), D["lim"], {"take_profit": .25, "max_hold": 59, "death_cross": False}, D["bc"], dates))
    jsr = tr["ret"].values
    del K, D, z
    kp = {}
    orig = bm.block

    def cap(key, name, res, d, t=None, **kw):
        kp["t"] = t
        return orig(key, name, res, d, t, **kw)
    bm.block = cap
    d = dates[s0:]
    bm.part2(d)
    dlr = kp["t"]["ret"].values
    kp.clear()
    bm.part1()
    anr = kp["t"]["ret"].values
    for n, r in (("静水（全部信号）", jsr), ("独立思考", dlr), ("压舱石", anr)):
        s = "".join("L" if x <= 0 else "W" for x in r)
        L = max(len(q) for q in s.split("W"))
        f = np.linspace(0, 3, 301)
        g = [np.mean(np.log1p(np.maximum(k * r, -.9999))) for k in f]
        print(f"{n}: {len(r)} 笔，平均 {P(r.mean(), 2)}，中位 {P(np.median(r), 2)}，胜率 {(r > 0).mean():.0%}；最惨一笔 {P(r.min())}，最差 1% {P(np.quantile(r, .01))}，跌超 15% 的占 {(r < -.15).mean():.1%}，跌超 25% 的占 {(r < -.25).mean():.1%}；"
              f"去掉赚得最多的 5% 后平均 {P(np.sort(r)[:int(len(r) * .95)].mean(), 2)}；单笔凯利仓位 {f[int(np.argmax(g))]:.2f} 倍" + (f"；最长连亏 {L} 笔" if len(r) < 1000 else ""))
    print(tr.sort_values("ret").head(8)[["code", "signal", "ret", "hold", "reason"]].to_string())
    print(kp["t"].sort_values("ret").head(5)[["signal", "ret"]].to_string())


def open_():
    """开盘、收盘执行的差别：A 股平均隔夜为负，理论上开盘买、收盘卖更划算。"""
    K = pd.read_pickle(bm.BASE / "best.pkl")
    D, pool = K["D"], None
    s0, O, C, H, dates = D["start_i"], D["O"], D["C"], D["H"], D["dates"]
    U = K["univ"] & (K["rp"] <= .10)
    pv = np.vstack([np.full((1, C.shape[1]), np.nan), C[:-1]])
    on, intr = O / pv - 1, C / O - 1
    ok = np.isfinite(on) & np.isfinite(intr) & (np.abs(on) < .11)
    for n, u in (("全部股票", K["univ"]), ("静水因子池", U), ("换手最低的 10 只（压舱石类）", None)):
        if u is None:
            x = pd.DataFrame(np.where(K["univ"] & ~K["lossy"], K["turn"][120], np.nan)).rank(axis=1).values
            u = x <= 10
        u = np.vstack([np.zeros((1, C.shape[1]), bool), u[:-1]]) & ok
        u[:s0] = False
        for lab, a, b in (("2017–2022", "2017", "2022-12-31"), ("2023 至今", "2023", "2099")):
            i = (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))
            q = lambda z: np.nanmean(np.nanmean(np.where(u[i], z[i], np.nan), axis=1)) * 1e4  # noqa: E731
            print(f"{n} {lab}：平均每天隔夜 {q(on):+.1f}，日内 {q(intr):+.1f}（万分之一）")
    # 独立思考：恐慌次日开盘买 vs 收盘买；到期开盘卖 vs 收盘卖
    del K, D


def basket():
    """鸡蛋不放一个篮子：三策略组合里留一部分给黄金 / 美股 ETF / 货币基金，每年重新平分。"""
    d, js, an, dl, _ = load()
    c = pd.Series(np.median(np.array(bm.combo(d, js, dl, an)), axis=0), index=d)
    e = pd.read_pickle(bm.BASE.parent.parent / "etf_px.pkl").reindex(d.union(pd.DatetimeIndex([]))).ffill().bfill()
    X = pd.DataFrame({"组合": c.pct_change(), "黄金": e["sh_518880"].pct_change(), "纳指": e["sh_513100"].pct_change()}).fillna(0)
    X["现金"] = .015 / 244
    print("周相关：", ((1 + X).resample("W-FRI").prod() - 1).corr().loc["组合"].round(2).to_dict())
    for n in ("黄金", "纳指"):
        s = stats((1 + X[n]).cumprod())
        print(n, "自己", P(s["cagr"]), P(s["mdd"]))
    for hair in (0, 1):
        Y = X.copy()
        if hair:                                                    # 打对折：每天扣掉一半的平均超额
            Y["组合"] -= X["组合"].mean() / 2
        for w in ({"组合": 1}, {"组合": .8, "现金": .2}, {"组合": .8, "黄金": .2}, {"组合": .7, "黄金": .15, "纳指": .15}):
            v, o, yr = pd.Series(w, dtype=float), [], None
            for t, r in Y.iterrows():
                if yr is not None and t.year != yr:
                    v = v.sum() * pd.Series(w, dtype=float)
                yr = t.year
                v = v * (1 + r[v.index])
                o.append(v.sum())
            q = stats(pd.Series(o, index=d))
            print("打对折" if hair else "原样", w, P(q["cagr"]), "前半", P(q["train"]), "后半", P(q["valid"]), "回撤", P(q["mdd"]), f"夏普 {q['sharpe']:.2f}")


def chase():
    """追着去年最好的策略换，和老老实实平分，差多少。2011–2016 用样本外那份曲线，2017 起用正式回测。"""
    d, js, an, dl, _ = load()
    mid = lambda cs: np.median(np.array(cs), axis=0)  # noqa: E731
    seg = [(d, mid(js), dl, mid(an))]
    f = bm.BASE.parent / "old" / "curves.pkl"
    if f.exists():
        x = pd.read_pickle(f)
        seg.insert(0, (x["d"], mid(x["js"]), x["dl"], mid(x["an"])))
    Y = pd.concat([pd.DataFrame({n: sa.yearly(np.asarray(c), dd) for n, c in zip(("静水", "独立", "压舱"), cs)}) for dd, *cs in seg])
    print((Y * 100).round(1).to_string())
    best, worst = Y.idxmax(axis=1).shift(1), Y.idxmin(axis=1).shift(1)
    q = Y.iloc[1:]
    g = lambda r: P((1 + r).prod() ** (1 / len(r)) - 1)  # noqa: E731
    a = pd.Series([q.loc[y, best[y]] for y in q.index], index=q.index)
    b = pd.Series([q.loc[y, worst[y]] for y in q.index], index=q.index)
    print(f"{q.index[0]}–{q.index[-1]} 每年年化：平分 {g(q.mean(axis=1))}；全押去年最好的 {g(a)}（最差一年 {P(a.min())}）；全押去年最差的 {g(b)}（最差一年 {P(b.min())}）；平分最差一年 {P(q.mean(axis=1).min())}")
    print("去年第一名，今年还是第一名的年数：", int((q.idxmax(axis=1) == best.loc[q.index]).sum()), "/", len(q), "；今年垫底：", int((q.idxmin(axis=1) == best.loc[q.index]).sum()))
    drop = pd.Series([q.loc[y].drop(worst[y]).mean() for y in q.index], index=q.index)
    print("每年踢掉去年最差的那个，剩下两个平分：", g(drop), "最差一年", P(drop.min()))


def late():
    """照做得不够好会怎样：恐慌时晚一天才敢买、晚两天买。"""
    import panic as pn
    d = load()[0]
    store_ = {}
    acc = pn.account

    def grab(a):
        store_["g"] = {k: pn.G[k] for k in ("sig", "pools", "s0")}
        return acc(a)
    pn.account = grab
    bm.part2(d)
    pn.account = acc
    K = pd.read_pickle(bm.BASE / "short_cache.pkl")
    ndt, m5 = K["ndt"], pd.Series(np.log1p(np.nan_to_num(K["mk"]))).rolling(5).sum().values
    sig, M = (ndt >= 50) | (m5 <= -.05), pn.G["pools"]["m"]
    # part2 最后一次跑的是"前 20 随机"，这里要的是前 5 名：重建
    out = {}
    orig = pn.G["pools"]

    def hook(a):
        out.setdefault("m5", pn.G["pools"]["m"].copy())
        return acc(a)
    pn.account = hook
    bm.part2(d)
    pn.account = acc
    M = out["m5"]
    sh = lambda x, k: np.vstack([np.zeros((k,) + x.shape[1:], x.dtype), x[:-k]]) if k else x  # noqa: E731
    for k in (0, 1, 2, 3):
        pn.G.update(pools={"m": sh(M, k)}, sig=np.r_[np.zeros(k, bool), sig[:len(sig) - k]])
        c = acc(("m", 10, None, None, "one", 0))[0]
        q = stats(pd.Series(c, index=d))
        print(f"独立思考 晚 {k} 天买：年化 {P(q['cagr'])}，回撤 {P(q['mdd'])}")


if __name__ == "__main__":
    t0 = time.time()
    import oos_test
    oos_test.patch(sys.argv[2] if len(sys.argv) > 2 else "full")
    {"cash": cash, "risk": risk, "open": open_, "basket": basket, "chase": chase, "late": late}[sys.argv[1]]()
    print(f"{time.time() - t0:.0f}s")
