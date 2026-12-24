"""不同金额做出来差多少：和纸上账户同样的规则（100 股取整、每笔最低 5 元佣金、没权限的板块不买、买不起换下一只），从 3 千到 100 万各跑一遍。

    python scripts/capital_tiers.py prep full|old|pre     # 信号和真实股价，数据来自 oos_test.py（含退市股、不偷看 ST、用当时的股本）；A、B、C 的名单来自 oos_abc.py
    python scripts/capital_tiers.py slots full|old        # 简单做法：每档金额拿几只合适
    python scripts/capital_tiers.py run full|old|pre MX M2 JS DL AN SP A B C
    python scripts/capital_tiers.py write                 # 合成 reports/capital_tiers.json（网页"纸上账户"页用）
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd

import backtest_main as bm
import oos_test
from anchor_vs_js import stats
from oos_fetch import DIR
from screener import fundpanel, store

CAPS = [3000, 5000, 10000, 20000, 30000, 50000, 100000, 200000, 500000, 1000000]
CM, ST, SL, MF = .00025, .0005, .001, 5
RULE = {"JS": dict(slots=5, tp=.25, maxd=60), "DL": dict(slots=5, tp=None, maxd=10), "AN": dict(slots=3), "SP": dict(slots=20), "S1": dict(slots=20), **{k: dict(slots=5, tp=.20, maxd=60) for k in "ABC"}}
SMALL, BIG = {"JS": 3, "DL": 3, "AN": 2}, {"JS": 5, "DL": 5, "AN": 3}      # 和 config 的 paper.plan 一致；10 万以下用 SMALL
SP_BY = [(0, 3), (20000, 5), (50000, 10), (100000, 20)]                      # 简单做法：钱越少只数越少，每只约 4000 元以上（config 的 simple.by_cap）
COMBO = {"MX": ("JS", "DL", "AN"), "M2": ("DL", "AN")}
G = {}


def prep(kind):
    import best_grid as bg
    oos_test.patch(kind)
    K = pd.read_pickle(bm.BASE / "best.pkl")
    D, codes = K["D"], list(K["codes"])
    d, s0 = D["dates"], D["start_i"]
    S = K["filt"] & (K["rp"] <= .10)
    for k in bg.COND:
        if k != "60线":
            S = S & K["comp"][k]
    ok = K["univ"] & ~K["lossy"]
    wk = [i for i in range(s0 - 1, len(d) - 1) if D["is_last"][i]]

    def top(x, t, n=60):
        z = np.where(ok[t] & np.isfinite(x[t]), x[t], np.inf)
        r = np.argsort(z, kind="stable")[:n]
        return r[np.isfinite(z[r])]
    p = lambda x: pd.DataFrame(np.where(K["univ"][wk], x[wk], np.nan)).rank(axis=1, pct=True).values  # noqa: E731
    s1 = dict(zip(wk, -((1 - p(K["vol20"])) + (1 - p(K["turn"][20])) + p(K["bp"]) + p(K["ep"]))))              # 简单做法再加一项低市盈率（optimize.py 的 S1）
    cur = store.read_meta("factors").set_index("code")["factor"].reindex(codes)
    out = dict(dates=d, codes=codes, s0=s0, wk=wk, O=D["O"].astype(np.float64), C=D["C"].astype(np.float64), H=D["H"].astype(np.float32), lim=D["lim"],
               F=store.hist_wide("factor", d, codes).bfill().fillna(cur).values.astype(np.float64),
               JS={t: np.flatnonzero(S[t]) for t in range(s0, len(d))}, AN={t: top(K["turn"][120], t) for t in wk}, SP={t: top(K["rp"], t) for t in wk}, S1={t: top(s1, t) for t in wk})
    del K, S, ok
    Z = pd.read_pickle(bm.BASE / "short_cache.pkl")                                   # 独立思考：打分和 backtest_main.part2 一样
    ndt, m5 = Z["ndt"], pd.Series(np.log1p(np.nan_to_num(Z["mk"]))).rolling(5).sum().values
    ts = np.flatnonzero(((ndt >= 50) | (m5 <= -.05)) & (np.arange(len(d)) >= s0))
    U, C = (Z["U"] & ~Z["js"])[ts], pd.DataFrame(Z["C"].astype(np.float64))
    fin = fundpanel._read("fin_q").sort_values(["code", "period"]).copy()
    fin["avail"] = fin.period.map(fundpanel.avail_date)
    fin["yoy"] = fin.dedt_q - fin.groupby("code").dedt_q.shift(4)
    yoy = fundpanel._asof_wide(fin.dropna(subset=["yoy"]), "yoy", d, codes).values[ts]
    tmv = (C.values[ts] / cur.values) * store.read_meta("shares").set_index("code").total_shares.reindex(codes).values
    rk = lambda x: pd.DataFrame(np.where(U, x, np.nan)).rank(axis=1, pct=True).fillna(.5).values  # noqa: E731
    sc = rk(yoy / tmv) + (1 - rk((C / C.shift(20) - 1).values[ts])) + (1 - rk((C / C.shift(60) - 1).values[ts]))
    sc = np.where(U & ~Z["lossy"][ts] & ~Z["blue"][ts], sc, -np.inf)
    out["DL"] = {int(t): (lambda q, i=i: q[np.isfinite(sc[i, q])])(np.argsort(-sc[i], kind="stable")[:20]) for i, t in enumerate(ts)}
    pd.to_pickle(out, DIR / kind / "tiers.pkl")
    print(kind, f"信号准备好：调仓 {len(wk)} 周，恐慌日 {len(ts)} 天")


def load(kind):
    G.update(pd.read_pickle(DIR / kind / "tiers.pkl"))
    f = DIR / kind / "abc.pkl"
    G.update({"sig" + k: v for k, v in pd.read_pickle(f).items()} if f.exists() else {})          # 加前缀：C 已经是收盘价
    c = G["codes"]
    G["star"] = np.array([x.startswith(("sh688", "sh689")) for x in c])
    G["gem"] = np.array([x.startswith(("sz300", "sz301", "sz302")) for x in c])


def one(a):
    """一次模拟。parts：{规则: 只数}。返回 (净值曲线, 每年手续费占资产, 平均仓位, 每年买入笔数)。
    信号多时随机挑（seed 决定挑到谁，也决定 4 周调仓从哪一周起）；seed 为负时 A、B、C 按优先顺序买，和纸上账户一样，但那只是一条路径，好坏有运气。"""
    parts, cap, seed = a
    O, C, H, F, lim, d, s0, star, gem = (G[k] for k in ("O", "C", "H", "F", "lim", "dates", "s0", "star", "gem"))
    n, rng, wk = len(d), np.random.default_rng(abs(seed)), set(G["wk"][seed % 4::4])
    right = ~star & ~gem if cap < 1e5 else ~star if cap < 5e5 else np.ones(len(star), bool)
    fee = lambda x: max(x * CM, MF)  # noqa: E731
    P = [dict(RULE[k], k=k, slots=s, cash=cap / len(parts), pos={}, sell=set(), buy=[]) for k, s in parts.items()]
    val = lambda p, j, t, px: p[0] * px[t, j] / p[3]  # noqa: E731                    股数 × 后复权价 ÷ 买入时因子 = 含分红再投入的市值
    eqs = lambda q, t: q["cash"] + sum(val(p, j, t, C) for j, p in q["pos"].items())  # noqa: E731
    cv, costs, nb, expo, last = np.empty(n - s0), 0., 0, 0., s0
    for t in range(s0 - 1, n):
        if t >= s0:
            for q in P:
                pe = eqs(q, t - 1)
                for j in list(q["sell"]):
                    if not np.isfinite(O[t, j]) or H[t, j] <= C[t - 1, j] * (1 - lim[j] + .003):
                        continue
                    b = q["pos"].pop(j)
                    x = val(b, j, t, O) * (1 - SL)
                    f = fee(x) + x * ST
                    if "log" in G:
                        G["log"].append((q["k"], j, b[2], t, (x - f) / (b[0] * b[1] / b[3] * (1 + SL)) - 1))
                    q["cash"] += x - f
                    costs += f
                    q["sell"].discard(j)
                for j in q["buy"]:
                    if len(q["pos"]) >= q["slots"]:
                        break
                    if j in q["pos"] or not np.isfinite(O[t, j]) or O[t, j] >= C[t - 1, j] * (1 + lim[j] - .003):
                        continue
                    px, per = O[t, j] / F[t, j] * (1 + SL), min(pe / q["slots"], q["cash"])
                    sh = int((per - max(per * CM, MF)) / px // 100 * 100)
                    if sh < (200 if star[j] else 100):
                        continue
                    f = fee(sh * px)
                    q["cash"] -= sh * px + f
                    costs += f
                    nb += 1
                    q["pos"][j] = [sh, O[t, j], t, F[t, j]]
                q["buy"] = []
            e = [eqs(q, t) for q in P]
            cv[t - s0] = sum(e)
            expo += 1 - sum(q["cash"] for q in P) / sum(e)
            if len(P) > 1 and t - last >= 244:                                       # 一年拉平一次，只转现金
                last, g = t, np.array(e) - sum(e) / len(e)
                give, need = np.array([min(max(x, 0), q["cash"]) for x, q in zip(g, P)]), np.maximum(-g, 0)
                am = min(give.sum(), need.sum())
                if am > 1:
                    for q, x, y in zip(P, give, need):
                        q["cash"] += am * (y / need.sum() - x / give.sum())
        if t + 1 >= n:
            break
        for q in P:
            per = (eqs(q, t) if t >= s0 else q["cash"]) / q["slots"]
            ok = lambda j: right[j] and C[t, j] / F[t, j] * (200 if star[j] else 100) * 1.012 + MF <= per  # noqa: B023,E731
            free = lambda: q["slots"] - (len(q["pos"]) - len(q["sell"]))  # noqa: B023,E731
            if q["k"] in ("AN", "SP", "S1"):
                if t not in wk and t != s0 - 1:
                    continue
                r = G[q["k"]].get(t)
                if r is None:
                    continue
                zone = r[:9] if q["k"] == "AN" else r[:3 * q["slots"]]
                q["sell"] |= {j for j in q["pos"] if j not in set(zone)}
                src = r[:3] if q["k"] == "AN" else zone                              # 压舱石名单固定，买不起就空着；简单做法顺着排名换下一只
                q["buy"] = [j for j in src if j not in q["pos"] and ok(j)][:max(free(), 0)]
                continue
            if t < s0:
                continue
            for j, p in q["pos"].items():
                if (q["tp"] and C[t, j] / p[1] - 1 >= q["tp"]) or t - p[2] >= q["maxd"] - 1:
                    q["sell"].add(j)
            if free() <= 0:
                continue
            if q["k"] == "DL":
                if t in G["DL"] and len(q["pos"]) <= len(q["sell"]):
                    q["buy"] = [j for j in G["DL"][t] if ok(j) and j not in q["pos"]]
                continue
            z = [j for j in G["JS" if q["k"] == "JS" else "sig" + q["k"]].get(t, ()) if j not in q["pos"] and ok(j)]
            if z:
                q["buy"] = (z if seed < 0 and q["k"] in "ABC" else list(rng.permutation(z)))[:free()]
    y = (n - s0) / 242.8
    return cv, costs / y / cv.mean(), expo / (n - s0), nb / y


def tier(pool, parts, cap, runs):
    d = G["dates"][G["s0"]:]
    R = pool.map(one, [(parts, cap, i) for i in range(runs)], chunksize=1)
    q = pd.DataFrame([stats(pd.Series(r[0], index=d)) for r in R]).median()
    return [round(float(x), nd) for x, nd in ((q.cagr, 4), (q.mdd, 3), (np.median([r[1] for r in R]), 4), (np.median([r[2] for r in R]), 2), (np.median([r[3] for r in R]), 1))]


def slots(kind):
    load(kind)
    with mp.get_context("fork").Pool(4) as pool:
        for cap in (5000, 10000, 20000, 50000, 100000, 1000000):
            print(kind, cap, "  ".join(f"{n} 只 {z[0]:+.1%}/{z[1]:.0%} 费{z[2]:.1%} 仓{z[3]:.0%} 买{z[4]:.0f}" for n in (3, 5, 10, 20) for z in [tier(pool, {"SP": n}, cap, 4)]), flush=True)


def run(kind, keys):
    load(kind)
    t0 = time.time()
    with mp.get_context("fork").Pool(4) as pool:
        for k in keys:
            rows = []
            for cap in CAPS:
                sl = SMALL if cap < 1e5 else BIG
                parts = {p: sl[p] for p in COMBO[k]} if k in COMBO else {k: [n for c, n in SP_BY if cap >= c][-1] if k in ("SP", "S1") else RULE[k]["slots"]}
                rows.append(tier(pool, parts, cap, 40 if "JS" in parts or k in "ABC" else 4))
            (DIR / kind / f"tier_{k}.json").write_text(json.dumps(rows))
            print(kind, k, " ".join(f"{c // 1000}千:{r[0]:+.1%}/{r[1]:.0%}/费{r[2]:.1%}/仓{r[3]:.0%}" for c, r in zip(CAPS, rows)), f"{time.time() - t0:.0f}s", flush=True)


def write():
    f = bm.ROOT / "reports" / "capital_tiers.json"
    o = json.loads(f.read_text())
    G.update(pd.read_pickle(DIR / "full" / "tiers.pkl"))
    o["period"], o["caps"] = [str(G["dates"][G["s0"]].date()), str(G["dates"][-1].date())], CAPS
    o["old_period"], o["old"], o["pre_period"], o["pre"] = ["2011-01-04", "2016-12-30"], {}, ["2007-01-04", "2010-12-31"], {}
    o.pop("stale", None)
    for k in ("MX", "M2", "SP", "JS", "DL", "AN", "A", "B", "C"):
        o["rules"][k] = [r[:4] for r in json.loads((DIR / "full" / f"tier_{k}.json").read_text())]
        for x in ("old", "pre"):
            o[x][k] = [r[:2] for r in json.loads((DIR / x / f"tier_{k}.json").read_text())]
    f.write_text(json.dumps(o, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("已写", f, f.stat().st_size)


if __name__ == "__main__":
    c, *a = sys.argv[1:]
    {"prep": lambda: prep(a[0]), "slots": lambda: slots(a[0]), "run": lambda: run(a[0], a[1:]), "write": write}[c]()
