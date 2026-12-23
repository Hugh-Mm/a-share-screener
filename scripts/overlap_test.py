"""几个策略同时看中同一只股票，后面会不会更好？只做研究，不改任何规则。

    python scripts/overlap_test.py signals    # 现行规则的真实信号：重合的和单独的比
    python scripts/overlap_test.py votes      # 把标准放宽成“各自最看好的 10%”，看票数越多是不是越好
    python scripts/overlap_test.py account    # 做成 5 只的账户：只买重合的、重合的优先、随便买
策略：静水回踩、独立思考、压舱石（换手率最低前 9 名）、A、B、C。需要 COMBO_CACHE 里 small_prep、best_grid、score_test 的缓存。
超额 = 减去股票池里其他股票同一天买、同一天卖的平均收益。训练期 2017–2022，验证期 2023 至今。
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import backtest as bt  # noqa: E402

BASE = Path(os.environ.get("COMBO_CACHE", tempfile.gettempdir()))
NAME = {"JS": "静水", "DL": "独立", "AN": "压舱", "A": "A", "B": "B", "C": "C"}
SPLIT = pd.Timestamp("2023-01-01")
np.seterr(all="ignore")


def load():
    """每个策略一张 天×股票 的布尔表。压舱石 = 最近一次周排名的前 9 名（状态，每天都算）。"""
    G = pd.read_pickle(BASE / "s0.pkl")
    n, m, s0 = len(G["dates"]), len(G["codes"]), G["s0"]
    M = {k: np.zeros((n, m), bool) for k in NAME}
    for k in ("JS", "A", "B", "C"):
        for t, a in G["sig"][k].items():
            M[k][t, a] = True
    for t, a in G["DL"].items():
        M["DL"][t, a[:5]] = True
    ws = sorted(G["AN"])
    for a, b in zip(ws, ws[1:] + [n]):
        M["AN"][a:b, G["AN"][a][:9]] = True
    M["AN"][:s0] = False
    return G, M


def recent(x, w):
    """最近 w 天内出现过。"""
    return pd.DataFrame(x.astype(np.float32)).rolling(w, min_periods=1).max().values > 0


def tstat(x):
    """按信号月份聚合后的 t 值：同一批信号扎堆，不能当成独立样本。"""
    g = x.groupby([x.index.year, x.index.month]).mean()
    return g.mean() / g.std() * np.sqrt(len(g)) if len(g) > 2 else np.nan


def signals():
    G, M = load()
    d, C, O, s0 = G["dates"], G["C"], G["O"], G["s0"]
    U = pd.read_pickle(BASE / "best.pkl")["filt"]
    bc = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["backtest"]
    fresh = M["JS"] | M["A"] | M["B"] | M["C"] | M["DL"]
    fresh[:s0] = False
    ti, ji = np.nonzero(fresh)
    z = np.zeros_like(C)
    t = pd.DataFrame(bt.simulate_trades([(a, b, 0) for a, b in zip(ti, ji)], list(G["codes"]), (O, G["H"], G["H"], C, z, z, z, z), G["lim"], {"take_profit": .20, "max_hold": 59, "death_cross": False}, bc, d))
    base = {}
    for e, x in set(zip(t.entry_i, t.exit_i)):
        base[(e, x)] = np.nanmean((C[x] / O[e])[U[e - 1]] - 1)
    t["ex"] = [r.ret - base[(r.entry_i, r.exit_i)] for r in t.itertuples()]
    si = d.get_indexer(t["signal"])
    t.index = pd.DatetimeIndex(t["signal"])
    tr = t.index < SPLIT

    def line(lab, m):
        m = np.asarray(m)
        if m.sum() < 20:
            return f"  {lab:<22} {m.sum()} 笔，太少"
        f = lambda q: f"{t.ret[q].mean():+.1%} 超额{t.ex[q].mean():+.1%}(t{tstat(t.ex[q]):+.1f}) 胜率{(t.ret[q] > 0).mean():.0%}"  # noqa: E731
        return f"  {lab:<22} {m.sum():>5} 笔 | 训 {f(m & tr)} | 验 {f(m & ~tr)}"
    print("统一卖法：第二天开盘买，收盘涨 20% 或满 60 天卖，已扣成本")
    for w in (1, 5, 20):
        cnt = sum(recent(M[k], w)[si, t["j"]].astype(int) for k in NAME)
        print(f"\n{'同一天' if w == 1 else f'最近 {w} 天内'}被几个策略看中")
        for k in (1, 2, 3):
            print(line(f"{k} 个" if k < 3 else "3 个以上", cnt == k if k < 3 else cnt >= 3))
    print("\n分开看：同一个策略的信号，有别的策略同时看中 / 只有它自己（最近 5 天内）")
    R = {k: recent(M[k], 5)[si, t["j"]] for k in NAME}
    for k in ("JS", "A", "B", "C", "DL"):
        own = M[k][si, t["j"]]
        oth = sum(R[x].astype(int) for x in NAME if x != k) > 0
        print(line(f"{NAME[k]}，有重合", own & oth))
        print(line(f"{NAME[k]}，只有自己", own & ~oth))
    print("\n两两重合（最近 5 天内）")
    ks = list(NAME)
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            q = R[a] & R[b]
            if q.sum() >= 20:
                print(line(f"{NAME[a]} + {NAME[b]}", q))
    # 静水 + 压舱：是重合有用，还是这几只股票本来就涨？拿同样的压舱石股票、没有别的信号的日子做对照（每 5 天取一天）
    q = R["JS"] & R["AN"]
    print(f"\n静水 + 压舱的 {q.sum()} 笔来自 {t['code'][q].nunique()} 只股票、{t['signal'][q].nunique()} 个信号日：", t["code"][q].value_counts().head(6).to_dict())
    alone = M["AN"] & ~sum(recent(M[k], 5).astype(int) for k in ("JS", "A", "B", "C", "DL")).astype(bool)
    alone[:, :] &= (np.arange(len(d)) % 5 == 0)[:, None]
    for lab, cs in (("压舱石股票，没有其他信号", None), ("  其中只看上面那几只", set(t["code"][q]))):
        a, b = np.nonzero(alone)
        x = pd.DataFrame(bt.simulate_trades([(i, j, 0) for i, j in zip(a, b) if cs is None or G["codes"][j] in cs], list(G["codes"]), (O, G["H"], G["H"], C, z, z, z, z), G["lim"], {"take_profit": .20, "max_hold": 59, "death_cross": False}, bc, d))
        x["ex"] = [r.ret - (np.nanmean((C[r.exit_i] / O[r.entry_i])[U[r.entry_i - 1]] - 1)) for r in x.itertuples()]
        x.index = pd.DatetimeIndex(x["signal"])
        print(f"  {lab} {len(x)} 笔 | " + " | ".join(f"{n} {x.ret[m].mean():+.1%} 超额{x.ex[m].mean():+.1%} 胜率{(x.ret[m] > 0).mean():.0%}" for n, m in (("训", x.index < SPLIT), ("验", x.index >= SPLIT))))
    print("\n重合比随机多多少倍（看是不是同一类股票）")
    for i, a in enumerate(ks):
        o = []
        for b in ks:
            if a != b:
                x, y = M[a][s0:] & U[s0:], M[b][s0:] & U[s0:]
                e = (x.sum(1) * y.sum(1) / np.maximum(U[s0:].sum(1), 1)).sum()
                o.append(f"{NAME[b]} {(x & y).sum() / e:.0f} 倍" if e > .5 else f"{NAME[b]} -")
        print(f"  {NAME[a]}：", "，".join(o))


def votes():
    import score_test as st
    K = pd.read_pickle(st.CACHE)
    st.G.update(K)
    F, U, d = K["F"], K["U"], K["dates"]
    P = lambda k, s: st.pr(s * F[k], U)  # noqa: E731
    lt, vol, pb, t120 = P("20日换手率", -1), P("20日波动率", -1), P("账面市值比 BP（1/PB）", 1), P("120日换手率", -1)
    small = np.where(P("20日换手率", 1) <= .5, P("流通市值", -1), -1)
    sty = {"静水的因子池": lt + vol + pb, "压舱石的低换手": t120, "独立思考的打分": P("扣非同比变化/市值", 1) + P("20日涨幅（短期反转）", -1) + P("60日涨幅", -1),
           "C 的小市值低换手": small, "总分": sum(P(k, s) for k, s in (("20日换手率", -1), ("20日成交额", -1), ("离20日线距离", -1), ("扣非同比变化/市值", 1), ("营收同比增长", 1)))}
    top = {k: pd.DataFrame(np.where(U, x, np.nan)).rank(axis=1, pct=True).values > .9 for k, x in sty.items()}
    tr = d < SPLIT
    for H in (20, 60):
        Y = np.where(U, K["Y"][H], np.nan)
        ex = Y - np.nanmean(Y, 1, keepdims=True)

        def say(lab, m):
            x = np.nanmean(np.where(m, ex, np.nan), 1)
            return f"  {lab:<16} 每天 {(m & U).sum(1).mean():>5.0f} 只 | " + " | ".join(f"{a} {np.nanmean(x[q]) * 100:+.2f}%(t{st.nw(x[q], H // 5):+.1f})" for a, q in (("训", tr), ("验", ~tr)))
        print(f"\n拿 {H} 天的超额收益")
        for k, x in top.items():
            print(say(k, x))
        n = sum(x.astype(int) for x in top.values())
        for k in range(6):
            if ((n == k) & U).sum() > 2000:
                print(say(f"得 {k} 票", n == k))
        n3 = sum(top[k].astype(int) for k in ("静水的因子池", "独立思考的打分", "C 的小市值低换手"))
        print("  只算三个差别较大的：")
        for k in range(4):
            if ((n3 == k) & U).sum() > 500:
                print(say(f"  得 {k} 票", n3 == k))


G = {}


def _acct(a):
    import small_account as sa
    lab, tp, i = a
    sa.TP, sa.HOLD = tp, 60
    S, n = G[lab]                                # n = 重合个数；给了就按它从多到少买，个数一样时每次随机排
    sa.G["S"], sa.G["prio"] = S, None if n is None else np.random.default_rng(i).random(S.shape, dtype=np.float32) * .9 - n
    r = sa.run_one(("S", 5, i))
    return r[0], r[1], r[2]


def account():
    import small_account as sa
    from anchor_vs_js import stats
    g, M = load()
    d, s0 = g["dates"], g["s0"]
    bc = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["backtest"]
    sa.G.update(O=g["O"], C=g["C"], H=g["H"], lim=g["lim"], bc=bc, start_i=s0, is_last=None, rank_n=None)
    al = M["JS"] | M["A"] | M["B"] | M["C"]
    for w in (1, 5):
        n = sum(recent(M[k], w).astype(np.int8) for k in NAME)
        tag = "当天" if w == 1 else "5 天内"
        G[f"静水+A+B+C 随便买（{tag}）"] = (al, None)
        G[f"  重合多的优先（{tag}）"] = (al, n)
        G[f"  只买重合的（{tag}）"] = (al & (n >= 2), None)
        G[f"  只买不重合的（{tag}）"] = (al & (n == 1), None)
        G[f"静水，只买重合的（{tag}）"] = (M["JS"] & (n >= 2), None)
        G[f"静水，只买不重合的（{tag}）"] = (M["JS"] & (n == 1), None)
    G["静水（现行规则）"] = (M["JS"], None)
    G.pop("静水+A+B+C 随便买（5 天内）")
    yrs = (d[-1] - d[s0]).days / 365.25
    with mp.get_context("fork").Pool(4) as p:
        for lab, (S, _) in G.items():
            r = p.map(_acct, [(lab, .25 if "静水，" in lab or "静水（" in lab else .20, i) for i in range(60)], chunksize=3)
            q = pd.DataFrame([stats(pd.Series(x[0], index=d[s0:])) for x in r])
            z = q.median()
            print(f"{lab:<24} 年化 {z.cagr:+.1%}（训 {z.train:+.1%} / 验 {z.valid:+.1%}）回撤 {z.mdd:.0%} 夏普 {z.sharpe:.2f} | 一半结果 {q.cagr.quantile(.25):+.1%}~{q.cagr.quantile(.75):+.1%} | 每年信号 {S[s0:].sum() / yrs:.0f} 买 {np.mean([x[1] for x in r]) / yrs:.0f} 仓位 {np.mean([x[2] for x in r]):.0%}", flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
