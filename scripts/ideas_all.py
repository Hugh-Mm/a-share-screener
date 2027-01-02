"""同样的三条改法（成交额门槛降到 1000 万、涨 30% 就卖马上换、不买近 20 天有过涨停的）用到所有做法上。方案和及格标准写在 reports/other_rules_20270102.md 第一节（先于结果提交），这里只负责算。

    python scripts/ideas_all.py abc full|old|pre       # A、B、C 在两种门槛下的买入名单
    python scripts/ideas_all.py lists full|old|pre     # 其余做法的两套名单。现在的门槛那套必须和正式名单逐个一样，不一样就报错
    python scripts/ideas_all.py run full|old|pre       # 每种做法 × 5 种规则 × 40 次运气
    python scripts/ideas_all.py show                   # 汇总；write 写网页用的 reports/other_rules.json
    python scripts/ideas_all.py caps full|old|pre      # 本金 5 万到 50 万，算上冲击成本；capshow 汇总并写 reports/capital_rows.json
机器选股那几行用 ideas_rules.py 的名单和账户（先跑过它的 lists、seeds、seeds_amt、amount、whole）。
"""
from __future__ import annotations

import json
import multiprocessing as mp
import pickle
import sys
import time

import numpy as np
import pandas as pd
import yaml

import backtest_main as bm
import best_grid as bg
import capital_tiers as ct
import ideas
import ideas_rules as IR
from oos_fetch import DIR
from screener import fundpanel, store

KIND, OUT, CAP, LOW = IR.KIND, IR.OUT, 50000, 1e7
WAYS = {"现在": {}, "① 门槛 1000 万": dict(low=True), "② 涨 30% 就卖": dict(tp30=True), "③ 不买涨停过的": dict(nolu=True), "三条都改": dict(low=True, tp30=True, nolu=True)}
ACC = {"静水回踩": ({"JS": 5}, CAP), "独立思考": ({"DL": 5}, CAP), "压舱石": ({"AN": 3}, CAP), "简单做法": ({"SP": 10}, CAP), "A 低波回调": ({"A": 5}, CAP), "B 调整转阳": ({"B": 5}, CAP), "C 横盘放量": ({"C": 5}, CAP),
       "三策略组合": ({"JS": 3, "DL": 3, "AN": 2}, CAP), "两策略组合": ({"DL": 3, "AN": 2}, CAP), "A 加简单做法": ({"A": 5, "SP": 5}, CAP), "股票那一半": ({"A": 3, "FD": 3}, CAP // 2), "机器选股": ({"ML": 10}, CAP)}
HALFS = {"一半股票一半分散": {"黄金": 1 / 6, "标普500": 1 / 6, "国债": 1 / 6}, "一半股票一半国债": {"国债": .5}}


# ---------------------------------------------------------------- 名单

def abc(kind):
    """A、B、C 的买入名单，只改 filters.min_amount。做法和 ideas.nomkt 一样：走到开进程池那一步就停，不写任何报告。"""
    import contextlib
    import io
    import tempfile
    from pathlib import Path

    import backtest as bt
    import oos_abc
    from screener import abc_rules
    main0, root, out = bt.main, bt.ROOT, {}

    class Ready(Exception):
        pass

    def stop(*_, **__):
        raise Ready

    def main():
        text, line = (root / "config.yaml").read_text(encoding="utf-8"), "  min_amount: 5.0e+7 "
        assert text.count(line) == 1
        for lab, v in (("now", "5.0e+7"), ("low", "1.0e+7")):
            with tempfile.TemporaryDirectory() as tmp:
                r = Path(tmp)
                (r / "reports").mkdir()
                (r / "config.yaml").write_text(text.replace(line, f"  min_amount: {v} "), encoding="utf-8")
                bt.ROOT, bt.mp_.get_context = r, lambda *_: type("P", (), {"Pool": staticmethod(stop)})()
                with contextlib.suppress(Ready):
                    main0()
                cfg = bt.yaml.safe_load((r / "config.yaml").read_text(encoding="utf-8"))
            for k in abc_rules.KEYS:
                rule = abc_rules.rule_of(cfg, k)
                form = bt.form_of(k, tuple(bt.OFF[x] for x in cfg["strategies"][k].get("skip") or []))
                B, r_ = abc_rules.buys(form, rule, bt.G["X"]), abc_rules.select(form, rule, bt.G["X"])[1]
                out.setdefault(lab, {})[k] = {int(t): np.flatnonzero(B[t])[np.argsort(r_[t, np.flatnonzero(B[t])], kind="stable")] for t in np.flatnonzero(B.any(1)) if t >= bt.G["start_i"]}
        raise Ready
    bt.main = main
    with contextlib.suppress(Ready), contextlib.redirect_stdout(io.StringIO()):
        oos_abc.main(kind)
    same("A、B、C", out["now"], pd.read_pickle(DIR / kind / "abc.pkl"))
    pd.to_pickle(out, OUT / f"all_abc_{kind}.pkl")
    print(kind, "A、B、C 和正式名单逐个一样；信号数", {k: (sum(map(len, out["now"][k].values())), sum(map(len, out["low"][k].values()))) for k in "ABC"}, flush=True)


def same(what, a, b):
    for k in a:
        x, y = {t: v for t, v in a[k].items() if len(v)}, {t: v for t, v in b[k].items() if len(v)}
        bad = [t for t in set(x) | set(y) if t not in x or t not in y or not np.array_equal(x[t], y[t])]
        assert not bad, f"{what} {k}：{len(bad)} 天和正式名单不一样，例如第 {min(bad)} 天"


def lists(kind):
    t0 = time.time()
    K, D, codes, d, qfq, has, c, F = ideas.base(kind)
    X, s0 = ideas.X, D["start_i"]
    with open(bm.BASE / "best.pkl", "rb") as f:
        raw = pickle.load(f)["univ"]                                               # 没有套"不是 ST"的那份：打分排名当初是在它里面排的
    with open(DIR / kind / "st.pkl", "rb") as f:
        st = pickle.load(f)
    cfg = yaml.safe_load((bm.ROOT / "config.yaml").read_text(encoding="utf-8"))
    fund = fundpanel.build(d, codes, qfq, cfg)
    amt, bars, fmv, r = X["amt"].rolling(20, min_periods=10).mean().values, np.cumsum(has, 0) + 1, X["fmv"].values, X["r"].values
    lock, ls4 = fund["unlock_bad"].fillna(False).values.astype(bool), fund["loss_streak"].values >= 4
    extra = has & (amt >= LOW)                                                     # 多出来的股票：除了成交额，其他条件照旧
    uni = {"now": raw, "low": raw | (extra & (bars >= 60) & (fmv >= 1e9) & ~lock & ~ls4)}
    filt = {"now": K["filt"], "low": K["filt"] | (extra & (bars >= 60) & (X["amt"].values > 0) & ~st & ~(r >= np.asarray(D["lim"])[None] - .003) & ~lock)}
    Z = pd.read_pickle(bm.BASE / "short_cache.pkl")
    cy = np.array([x[2:5] in ("300", "301", "302") for x in codes])
    U = {"now": Z["U"], "low": Z["U"] | (extra & (bars > 120) & (fmv >= 2e9) & ~st & ~cy[None])}
    wk = [i for i in range(s0 - 1, len(d) - 1) if D["is_last"][i]]
    ndt, m5 = Z["ndt"], pd.Series(np.log1p(np.nan_to_num(Z["mk"]))).rolling(5).sum().values
    ts = np.flatnonzero(((ndt >= 50) | (m5 <= -.05)) & (np.arange(len(d)) >= s0))
    C = pd.DataFrame(Z["C"].astype(np.float64))
    fin = fundpanel._read("fin_q").sort_values(["code", "period"]).copy()
    fin["avail"] = fin.period.map(fundpanel.avail_date)
    fin["yoy"] = fin.dedt_q - fin.groupby("code").dedt_q.shift(4)
    yoy = fundpanel._asof_wide(fin.dropna(subset=["yoy"]), "yoy", d, codes).values[ts]
    cur = store.read_meta("factors").set_index("code")["factor"].reindex(codes)
    tmv = (C.values[ts] / cur.values) * store.read_meta("shares").set_index("code").total_shares.reindex(codes).values
    r20, r60 = (C / C.shift(20) - 1).values[ts], (C / C.shift(60) - 1).values[ts]
    out = {}
    for lab, u in uni.items():
        p = lambda x: pd.DataFrame(np.where(u, x, np.nan)).rank(axis=1, pct=True).values  # noqa: B023,E731
        if lab == "now":
            rp = K["rp"]
            z = pd.DataFrame(np.where(u, ((1 - p(K["vol20"])) + (1 - p(K["turn"][20])) + p(K["bp"])) / 3, np.nan)).rank(axis=1, ascending=False).values
            print(kind, "打分排名重算一遍，和存的相差最多", f"{np.nanmax(np.abs(z / np.nanmax(z, 1, keepdims=True) - rp)[s0:]):.1e}", f"{time.time() - t0:.0f}s", flush=True)
        else:
            z = pd.DataFrame(np.where(u, ((1 - p(K["vol20"])) + (1 - p(K["turn"][20])) + p(K["bp"])) / 3, np.nan)).rank(axis=1, ascending=False).values
            rp = (z / np.nanmax(z, axis=1, keepdims=True)).astype(np.float32)
        S = filt[lab] & (rp <= .10)
        for k in bg.COND:
            if k != "60线":
                S = S & K["comp"][k]
        ok = u & ~st & ~K["lossy"]

        def top(x, t, n=60):
            z = np.where(ok[t] & np.isfinite(x[t]), x[t], np.inf)  # noqa: B023
            q = np.argsort(z, kind="stable")[:n]
            return q[np.isfinite(z[q])]
        js = Z["js"] if lab == "now" else u & (rp <= .10)
        V = (U[lab] & ~js)[ts]
        rk = lambda x: pd.DataFrame(np.where(V, x, np.nan)).rank(axis=1, pct=True).fillna(.5).values  # noqa: B023,E731
        sc = np.where(V & ~Z["lossy"][ts] & ~Z["blue"][ts], rk(yoy / tmv) + (1 - rk(r20)) + (1 - rk(r60)), -np.inf)
        out[lab] = dict(JS={t: np.flatnonzero(S[t]) for t in range(s0, len(d))}, AN={t: top(K["turn"][120], t) for t in wk}, SP={t: top(rp, t) for t in wk},
                        DL={int(t): (lambda q, i=i: q[np.isfinite(sc[i, q])])(np.argsort(-sc[i], kind="stable")[:20]) for i, t in enumerate(ts)})  # noqa: B023
    T = pd.read_pickle(DIR / kind / "tiers.pkl")
    same("正式名单", out["now"], T)
    A = pd.read_pickle(OUT / f"all_abc_{kind}.pkl")
    for lab in out:
        out[lab] |= A[lab]
    lu = np.nan_to_num(ideas.FEAT["涨停次数20"](X).values) > 0
    pd.to_pickle(dict(L=out, lu=lu, amt=amt.astype(np.float32), vol=np.asarray(K["vol20"], np.float32)), OUT / f"all_{kind}.pkl", protocol=4)
    cnt = lambda x: sum(map(len, x.values()))  # noqa: E731
    only = lambda k, n: float(np.mean([len(set(out["low"][k][t][:n]) - set(out["now"][k][t][:n])) / n for t in out["low"][k]]))  # noqa: E731
    print(kind, "名单和正式的逐个一样。静水信号", (cnt(out["now"]["JS"]), cnt(out["low"]["JS"])), "；门槛降低后，前几名里换掉的：", {"压舱石前 3": f"{only('AN', 3):.0%}", "简单做法前 10": f"{only('SP', 10):.0%}", "独立思考前 5": f"{only('DL', 5):.0%}"}, f"{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- 账户

def sim(parts, cap, i, S, o, keep=None, lu=None, total=None, slip=None):
    """和 ideas.sim 一样的账户，多两个开关：tp30（涨 30% 就卖；定期调仓的马上从最近一次名单里补下一名）、lu（哪些股票近 20 天有过涨停，不买）。S：{做法: {天: 名单}}。keep：这次运气里能买的股票。
    total：整个账户多少钱（决定能不能买创业板、科创板），不给就是 cap。slip(t, j, 金额)：这次买卖比开盘价差多少，不给就一律 0.1%。"""
    G = ct.G
    O, C, H, F, lim, s0, star, gem = (G[k] for k in ("O", "C", "H", "F", "lim", "s0", "star", "gem"))
    n, rng, wk = len(O), np.random.default_rng(abs(i)), set(G["wk"][i % 4::4])
    acc = total or cap
    right = ~star & ~gem if acc < 1e5 else ~star if acc < 5e5 else np.ones(len(star), bool)
    SL, ST, CM, MF = ct.SL, ct.ST, ct.CM, ct.MF
    gap = slip or (lambda *_: SL)
    fee = lambda x: max(x * CM, MF)  # noqa: E731
    P = [dict(ct.RULE.get(k, {}), k=k, slots=s, cash=cap / len(parts), pos={}, sell=set(), buy=[], zone=[], out=set()) for k, s in parts.items()]
    for q in P:
        if o.get("tp30"):
            q["tp"] = .30
    val = lambda p, j, t, px: p[0] * px[t, j] / p[3]  # noqa: E731
    eqs = lambda q, t: q["cash"] + sum(val(p, j, t, C) for j, p in q["pos"].items())  # noqa: E731
    cv, last, nb = np.empty(n - s0), s0, 0
    for t in range(s0 - 1, n):
        if t >= s0:
            for q in P:
                pe = eqs(q, t - 1)
                for j in list(q["sell"]):
                    if not np.isfinite(O[t, j]) or H[t, j] <= C[t - 1, j] * (1 - lim[j] + .003):
                        continue
                    x = val(q["pos"].pop(j), j, t, O)
                    x = x * (1 - gap(t, j, x))
                    q["cash"] += x - fee(x) - x * ST
                    q["sell"].discard(j)
                    if "log" in o:
                        o["log"].append((q["k"], "卖", t, j))
                for j in q["buy"]:
                    if len(q["pos"]) >= q["slots"]:
                        break
                    if j in q["pos"] or not np.isfinite(O[t, j]) or O[t, j] >= C[t - 1, j] * (1 + lim[j] - .003):
                        continue
                    per = min(pe / q["slots"], q["cash"])
                    px = O[t, j] / F[t, j] * (1 + gap(t, j, per))
                    sh = int((per - max(per * CM, MF)) / px // 100 * 100)
                    if sh < (200 if star[j] else 100):
                        continue
                    q["cash"] -= sh * px + fee(sh * px)
                    q["pos"][j] = [sh, O[t, j], t, F[t, j]]
                    nb += 1
                    if "log" in o:
                        o["log"].append((q["k"], "买", t, j))
                q["buy"] = []
            e = [eqs(q, t) for q in P]
            cv[t - s0] = sum(e)
            if len(P) > 1 and t - last >= 244:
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
            can = lambda r: r[(keep[r] if keep is not None else True) & (~lu[t, r] if lu is not None else True)] if keep is not None or lu is not None else r  # noqa: B023,E731
            if q["k"] in ("AN", "SP", "FD", "ML"):
                if t in wk or t == s0 - 1:
                    r = S[q["k"]].get(t)
                    if r is None:
                        continue
                    if keep is not None:
                        r = r[keep[r]]
                    if lu is not None:
                        r = r[~lu[t, r] | np.isin(r, list(q["pos"]))]                 # 手里已有的不受影响
                    if q["k"] == "ML" and o.get("low"):
                        r = r[(_amt[t, r] >= LOW) | np.isin(r, list(q["pos"]))]        # 机器的名单是没有门槛的股票池训练的，在这里套 1000 万
                    zone = r[:9] if q["k"] == "AN" else r[:30] if q["k"] == "ML" else r[:3 * q["slots"]]
                    q["sell"] |= {j for j in q["pos"] if j not in set(zone)}
                    q["zone"], q["out"] = zone, set()
                    q["buy"] = [j for j in (r[:3] if q["k"] == "AN" else zone) if j not in q["pos"] and ok(j)][:max(free(), 0)]
                elif o.get("tp30") and t >= s0:
                    hit = {j for j, p in q["pos"].items() if j not in q["sell"] and C[t, j] / p[1] - 1 >= .30}
                    q["sell"] |= hit
                    q["out"] |= hit
                    if hit or len(q["pos"]) < q["slots"]:
                        q["buy"] = [j for j in q["zone"] if j not in q["pos"] and j not in q["out"] and ok(j)][:max(free(), 0)]
                continue
            if t < s0:
                continue
            for j, p in q["pos"].items():
                if (q["tp"] and C[t, j] / p[1] - 1 >= q["tp"]) or t - p[2] >= q["maxd"] - 1:
                    q["sell"].add(j)
            if free() <= 0:
                continue
            if q["k"] == "DL":
                if t in S["DL"] and len(q["pos"]) <= len(q["sell"]):
                    q["buy"] = [j for j in can(S["DL"][t]) if ok(j) and j not in q["pos"]]
                continue
            r = S[q["k"]].get(t)
            z = [j for j in can(r) if j not in q["pos"] and ok(j)] if r is not None and len(r) else []
            if z:
                q["buy"] = list(rng.permutation(z))[:free()]
    return cv / cap, nb


def _job(x):
    a, w, i = x
    parts, cap = ACC[a]
    o = WAYS[w]
    if "ML" in parts:                                                             # 机器：用 ideas_rules 的账户，名单轮流用 3 次训练
        ls = (IR.FREE3 if o.get("low") else IR.NOW4[1:])
        oo = dict(slots=10, ask=(("额≥1000万",) if o.get("low") else ()) + (("没有涨停",) if o.get("nolu") else ())) | (dict(tp=.3, again=True) if o.get("tp30") else {})
        c, nb = IR.account(oo, i, _ML[ls[i // 4 % 3]], _M, cap=cap)
        return c.astype(np.float32), nb
    c, nb = sim(parts, cap, i, _S["low" if o.get("low") else "now"], o, keep=_M["keep"][i // 4], lu=_lu if o.get("nolu") else None)
    return c.astype(np.float32), nb


def setup(kind):
    global _M, _S, _lu, _ML
    _M, d = IR.ready(kind)
    x = pd.read_pickle(OUT / f"all_{kind}.pkl")
    _S, _lu = x["L"], x["lu"]
    shut = _M["door"]["两条"]
    for lab in _S:
        _S[lab]["FD"] = {t: (v[:0] if shut[t] else v) for t, v in _S[lab]["SP"].items()}          # 带防火门的简单做法
    _ML = {}
    for f in ("lists_seed.pkl", "lists_amt_seed.pkl", "lists.pkl"):
        _ML |= {("重训1" if k == "现在" else k): v[kind] for k, v in pd.read_pickle(OUT / f).items()}
    return d


def run(kind):
    t0 = time.time()
    d = setup(kind)
    G = ct.G
    for a, (parts, cap) in ACC.items():                                            # 什么都不改、不拿掉股票，要和 ideas.sim 一分不差
        if "FD" in parts or "ML" in parts:
            continue
        for i in (0, 1, 6):
            x, y = ideas.sim(parts, cap, i)[0] / cap, sim(parts, cap, i, _S["now"], {})[0]
            assert np.array_equal(x, y), (a, i, np.abs(x / y - 1).max())
    G["SP"] = G["SP1"]
    for i in (0, 1, 6):                                                            # 带防火门的那种另外核对
        x, y = ideas.sim({"A": 3, "SP": 3}, CAP // 2, i)[0] / (CAP // 2), sim({"A": 3, "FD": 3}, CAP // 2, i, _S["now"], {})[0]
        assert np.array_equal(x, y), ("FD", i)
    print(kind, "和原来的程序比，10 种做法的净值完全相同", f"{time.time() - t0:.0f}s", flush=True)
    J = [(a, w, i) for a in ACC for w in WAYS for i in range(40)]
    with mp.get_context("fork").Pool(4) as pool:
        R = pool.map(_job, J, chunksize=8)
    y, out = len(R[0][0]) / 244, {}
    for (a, w, _), r in zip(J, R):
        out.setdefault((a, w), []).append(r)
    pd.to_pickle(dict(d=d[G["s0"]:], out={k: (np.array([x[0] for x in v]), float(np.mean([x[1] for x in v])) / y) for k, v in out.items()}), OUT / f"all_run_{kind}.pkl", protocol=4)
    print(kind, len(J), "次", f"{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- 不同本金（方案写在 reports/capital_20270102.md 第一节）

CAPS = (50000, 100000, 200000, 300000, 400000, 500000)
CAPN = ["静水回踩", "独立思考", "压舱石", "简单做法", "A 低波回调", "B 调整转阳", "C 横盘放量", "三策略组合", "两策略组合", "A 加简单做法", "股票那一半", "机器选股", "机器 3 只", "机器 5 只", "机器 10 只"]


def parts_of(a, T):
    """这个本金下买哪几份、每份几只，股票部分一共多少钱。"""
    by = lambda x: [n for c, n in ct.SP_BY if x >= c][-1]  # noqa: E731
    S = ct.BIG if T >= 100000 else ct.SMALL
    if a in ("静水回踩", "独立思考", "压舱石", "A 低波回调", "B 调整转阳", "C 横盘放量", "机器选股"):
        return ACC[a][0], T
    return {"简单做法": ({"SP": by(T)}, T), "三策略组合": (dict(S), T), "两策略组合": ({k: S[k] for k in ("DL", "AN")}, T), "A 加简单做法": ({"A": 5, "SP": by(T / 2)}, T),
            "股票那一半": ({"A": 3 if T / 4 < 20000 else 5, "FD": by(T / 4)}, T / 2), "机器 3 只": ({"ML": 3}, T * 2 / 3), "机器 5 只": ({"ML": 5}, T * 2 / 3), "机器 10 只": ({"ML": 10}, T * 2 / 3)}[a]


def _gap(t, j, x):
    """平方根公式：0.05% + 日波动 × √(金额 ÷ 日均成交额)，最低 0.1%。用前一天收盘就知道的数。"""
    v = .0005 + _vol[t - 1, j] * (x / _amt[t - 1, j]) ** .5 if _amt[t - 1, j] > 0 else np.nan
    return max(.001, v) if v == v else .005                                       # 没有数据的（刚复牌）按 0.5%


SHOW = {"机器选股": "三条都改", "机器 3 只": "三条都改", "机器 10 只": "三条都改"}                # 其他做法用现在的规则


def _capjob(x):
    a, w, T, i, acc = x if len(x) == 5 else (*x, x[2])                              # acc：按多大的账户决定能买哪些板块
    parts, cap = parts_of(a, T)
    o, low = WAYS[w], "low" if WAYS[w].get("low") else "now"
    S = {"ML": _R[low][i // 4 % 3]} if "ML" in parts else _S[low]
    c, nb = sim(parts, cap, i, S, o, keep=_M["keep"][i // 4], lu=_lu if o.get("nolu") else None, total=acc, slip=_gap)
    return c.astype(np.float32), nb


def boards(kind):
    """补充（看过 caps 的结果以后才加的）：只买主板、或者 50 万时不买科创板，会差多少。"""
    d = capready(kind)
    J = [(a, SHOW.get(a, "现在"), T, i, acc) for a in CAPN if a != "机器 5 只" for T in CAPS[1:] for acc in ((50000,) if T < 500000 else (50000, 400000)) for i in range(40)]
    with mp.get_context("fork").Pool(4) as pool:
        R = pool.map(_capjob, J, chunksize=8)
    out = {}
    for (a, w, T, _, acc), r in zip(J, R):
        out.setdefault((a, w, T, "只买主板" if acc == 50000 else "不买科创板"), []).append(r[0])
    pd.to_pickle(dict(d=d[ct.G["s0"]:], out={k: np.array(v) for k, v in out.items()}), OUT / f"boards_{kind}.pkl", protocol=4)
    print(kind, len(J), "次")


def capready(kind):
    global _amt, _vol, _R
    d = setup(kind)
    x = pd.read_pickle(OUT / f"all_{kind}.pkl")
    _amt, _vol = x["amt"], x["vol"]
    shut, none = _M["door"]["两条"], np.array([], int)
    _R = {lab: [{t: (none if shut[t] else np.asarray(r, int)) for t, r in _ML[v].items()} for v in vs] for lab, vs in (("now", IR.NOW4[1:]), ("low", IR.FREE3))}
    return d


def caps(kind):
    t0 = time.time()
    d = capready(kind)
    for w in ("现在", "三条都改"):                                                   # 机器换成这里的账户来算，不加冲击成本时要和 ideas_rules 的一分不差
        for i in (0, 5, 22):
            o = WAYS[w]
            a = sim({"ML": 10}, CAP, i, {"ML": _R["low" if o.get("low") else "now"][i // 4 % 3]}, o, keep=_M["keep"][i // 4], lu=_lu if o.get("nolu") else None)[0].astype(np.float32)
            b = _job(("机器选股", w, i))[0]
            assert np.abs(a / b - 1).max() < 1e-6, (w, i, np.abs(a / b - 1).max())
    print(kind, "机器选股两种程序算出来一样", f"{time.time() - t0:.0f}s", flush=True)
    J = [(a, w, T, i) for a in CAPN for w in ("现在", "三条都改") for T in CAPS for i in range(40)]
    with mp.get_context("fork").Pool(4) as pool:
        R = pool.map(_capjob, J, chunksize=8)
    y, out = len(R[0][0]) / 244, {}
    for (a, w, T, _), r in zip(J, R):
        out.setdefault((a, w, T), []).append(r)
    pd.to_pickle(dict(d=d[ct.G["s0"]:], out={k: (np.array([x[0] for x in v]), float(np.mean([x[1] for x in v])) / y) for k, v in out.items()}), OUT / f"caps_{kind}.pkl", protocol=4)
    print(kind, len(J), "次", f"{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- 汇总

HALF, med = IR.HALF, np.median


def curves():
    """三段接起来：{(做法, 规则): 40 × 天}。一半股票的两种，在这里和黄金、标普、国债按比例合起来，每年第一个交易日恢复一次。"""
    import ideas_assets
    R = {k: pd.read_pickle(OUT / f"all_run_{k}.pkl") for k in KIND}
    d, C, N = pd.DatetimeIndex(np.concatenate([R[k]["d"].values for k in KIND])), {}, {}
    for v in R["pre"]["out"]:
        x = [R[k]["out"][v][0].astype(np.float64) for k in KIND]
        x[1] = x[1] * x[0][:, -1:]
        x[2] = x[2] * x[1][:, -1:]
        C[v], N[v] = np.concatenate(x, axis=1), sum(w * R[k]["out"][v][1] for w, k in zip((3 / 19, 6 / 19, 10 / 19), KIND))
    A, new = ideas_assets.daily(d), np.r_[False, d.year[1:] != d.year[:-1]]
    for name, mix in HALFS.items():
        w, a = np.array([.5, *mix.values()]), A[list(mix)].values
        for way in WAYS:
            c = C[("股票那一半", way)]
            r = np.diff(np.c_[np.ones(len(c)), c], axis=1) / np.c_[np.ones(len(c)), c[:, :-1]]
            v, o = np.tile(w, (len(c), 1)), np.empty_like(c)
            for t in range(c.shape[1]):
                if new[t]:
                    q = v.sum(1, keepdims=True)
                    v = w * (q - np.abs(v - w * q).sum(1, keepdims=True) * .001)
                v = v * np.c_[1 + r[:, t], np.tile(1 + a[t], (len(c), 1))]
                o[:, t] = v.sum(1)
            C[(name, way)], N[(name, way)] = o, N[("股票那一半", way)]
    for way in WAYS:
        C.pop(("股票那一半", way)), N.pop(("股票那一半", way))
    return d, C, N


def show():
    d, C, N = curves()
    names, ways = list(dict.fromkeys(a for a, _ in C)), list(WAYS)
    j = np.flatnonzero(d.year == 2026)
    S = {v: [IR.seg(c, d, *h) for h in ((2008, 2026), *HALF)] for v, c in C.items()}
    Y = {v: c[:, j[-1]] / c[:, j[0] - 1] - 1 for v, c in C.items()}
    M = {v: IR.monthly(c, d)[0] for v, c in C.items()}
    Z = {"对照": np.zeros(len(next(iter(M.values()))))} | {(a, w): M[(a, w)] - M[(a, "现在")] for a in names for w in ways[1:]}
    t, top = IR.luck(Z, "对照")
    print(f"{len(t)} 种其实都没用时，最好的那种 t 值中位 {med(top):.1f}，95% 不超过 {np.quantile(top, .95):.1f}\n")
    rows = []
    for a in names:
        e = pd.DataFrame(C[(a, "现在")].T, index=d).resample("ME").last()
        for w in ways:
            x, b = S[(a, w)], S[(a, "现在")]
            D = [(float(med(p[0] - q[0])), float(med(p[1] - q[1]))) for p, q in zip(x[1:], b[1:])]
            good = all(u >= -.005 and z >= -.02 for u, z in D) and any(u >= .01 or z >= .03 for u, z in D)
            rows.append(dict(name=a, way=w, all=float(med(x[0][0])), dd=float(med(x[0][1])), a1=float(med(x[1][0])), d1=float(med(x[1][1])), a2=float(med(x[2][0])), d2=float(med(x[2][1])), y=float(med(Y[(a, w)])), n=N[(a, w)],
                             da1=D[0][0], dd1=D[0][1], da2=D[1][0], dd2=D[1][1], t=float(t.get((a, w), 0)), p=float((top >= t.get((a, w), -9)).mean()), good=bool(good)))
            r = rows[-1]
            print(f"{a:<10} {w:<12} 19 年 {r['all']:+.1%}/{r['dd']:.0%}  08–16 {r['a1']:+.1%}/{r['d1']:.0%}  17–26 {r['a2']:+.1%}/{r['d2']:.0%}  2026 年 {r['y']:+.1%}  一年买 {r['n']:.0f}" + ("" if w == "现在" else f"  差 {r['da1']:+.1%}/{r['dd1']:+.0%}、{r['da2']:+.1%}/{r['dd2']:+.0%}  t {r['t']:+.1f}（碰巧 {r['p']:.0%}）{'  ✓' if good else ''}"))
        del e
    print("\n每条改法对所有手工做法的平均影响（年化，2008–2016、2017–2026）：")
    hand = [a for a in ("静水回踩", "独立思考", "压舱石", "简单做法", "A 低波回调", "B 调整转阳", "C 横盘放量")]
    for w in ways[1:]:
        q = [r for r in rows if r["way"] == w and r["name"] in hand]
        print(f"   {w}：{np.mean([r['da1'] for r in q]):+.1%}、{np.mean([r['da2'] for r in q]):+.1%}；两段都变好的 {sum(r['da1'] > 0 and r['da2'] > 0 for r in q)} / {len(q)}")
    T = pd.read_pickle(DIR / "risk_final.pkl")
    ew = T["ew"].pct_change()
    hs = T["hs"].resample("ME").last().pct_change()
    an = lambda m, a, b: float(np.expm1(np.log1p(m[a:b]).mean() * 12))  # noqa: E731
    bench = {k: [an(m, "2008", "2026"), an(m, "2008", "2016"), an(m, "2017", "2026"), float((1 + m["2026"]).prod() - 1)] for k, m in (("全市场每只都买一点", ew), ("沪深300（不含分红）", hs))}
    print("对照", {k: [f"{x:+.1%}" for x in v] for k, v in bench.items()})
    pd.to_pickle(dict(rows=rows, top=top, bench=bench), OUT / "all_sum.pkl")


PLAN = "新方案"                                                                  # 机器 3 只占 2/3，标普500、黄金各 1/6


def say(r):
    if r["p"] <= .05:
        return "有用，不像碰巧"
    if r["good"]:
        return f"两段都没变差，碰巧的可能 {r['p']:.0%}" if r["p"] < .5 else "两段都没变差，但和碰巧分不开"
    if max(r["da1"], r["da2"]) >= .01 and min(r["dd1"], r["dd2"]) < -.02:
        return "多赚一点，但跌得更深"
    return "没有可靠的差别"


def write():
    """网页测试区用的 reports/other_rules.json，并打印报告里的表。"""
    Q = pd.read_pickle(OUT / "all_sum.pkl")
    R = {(r["name"], r["way"]): r for r in Q["rows"]}
    W = {r["name"]: r for r in pd.read_pickle(OUT / "whole_sum.pkl")["rows"]}
    rows = []
    for a in dict.fromkeys(r["name"] for r in Q["rows"]):
        b, e = R[(a, "现在")], R[(a, "三条都改")]
        rows.append(dict(name=a, now=b, new=e, say=say(e)))
    rows.append(dict(name=PLAN, now=W["现在的规则"], new=W["三条都改"], say="有用，不像碰巧"))
    rows.sort(key=lambda r: -r["new"]["all"])
    f = lambda x: {k: round(x[k], 6) for k in ("all", "dd", "a1", "d1", "a2", "d2", "y")}  # noqa: E731
    out = dict(date="2027-01-02", rows=[dict(name=r["name"], say=r["say"], now=f(r["now"]), new=f(r["new"])) for r in rows], bench={k: [round(x, 6) for x in v] for k, v in Q["bench"].items()})
    (bm.ROOT / "reports" / "other_rules.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    c = lambda a, d: f"{a:+.1%} / {d:.0%}".replace("-", "−")  # noqa: E731
    g = lambda x: f"{x:+.1%}".replace("-", "−")  # noqa: E731
    print("| 做法（5 万元） | 2008–2026：现在 | 三条都改 | 2008–2016：现在 | 三条都改 | 2017–2026：现在 | 三条都改 | 2026 年：现在 | 三条都改 | 三条有没有用 |\n" + "| --- " * 10 + "|")
    for r in rows:
        n, e = r["now"], r["new"]
        print(f"| {r['name']} | {c(n['all'], n['dd'])} | {c(e['all'], e['dd'])} | {c(n['a1'], n['d1'])} | {c(e['a1'], e['d1'])} | {c(n['a2'], n['d2'])} | {c(e['a2'], e['d2'])} | {g(n['y'])} | {g(e['y'])} | {r['say']} |")
    for k, v in Q["bench"].items():
        print(f"| 对照：{k} | {g(v[0])} | | {g(v[1])} | | {g(v[2])} | | {g(v[3])} | | |")
    z = lambda x, nd: (lambda v: f"{v:.{nd}f}" if v == 0 else f"{v:+.{nd}f}")(round(x * 100, nd) + 0.0)  # noqa: E731                                不写 −0.0
    u = lambda r: f"{z(r['da1'], 1)}、{z(r['da2'], 1)}（{z(r['dd1'], 0)}、{z(r['dd2'], 0)}；t {r['t']:+.1f}）".replace("-", "−")  # noqa: E731
    print("\n| 做法 | ① 门槛 1000 万 | ② 涨 30% 就卖 | ③ 不买涨停过的 | 三条都改 |\n| --- | --- | --- | --- | --- |")
    for r in rows:
        if r["name"] != PLAN:
            print(f"| {r['name']} | " + " | ".join(u(R[(r["name"], w)]) for w in list(WAYS)[1:]) + " |")


def mixed(c, w, a, new):
    """c：40 × 天的股票净值，占 w[0]；其余按 w[1:] 放在 a 的几列资产里。每年第一个交易日恢复一次比例，换手扣 0.1%。"""
    w = np.array(w)
    r = np.diff(np.c_[np.ones(len(c)), c], axis=1) / np.c_[np.ones(len(c)), c[:, :-1]]
    v, o = np.tile(w, (len(c), 1)), np.empty_like(c)
    for t in range(c.shape[1]):
        if new[t]:
            q = v.sum(1, keepdims=True)
            v = w * (q - np.abs(v - w * q).sum(1, keepdims=True) * .001)
        v = v * np.c_[1 + r[:, t], np.tile(1 + a[t], (len(c), 1))]
        o[:, t] = v.sum(1)
    return o


def capshow():
    """不同本金：汇总，写 reports/capital_rows.json（网页测试区用）。"""
    import ideas_assets
    R = {k: pd.read_pickle(OUT / f"caps_{k}.pkl") for k in KIND}
    d = pd.DatetimeIndex(np.concatenate([R[k]["d"].values for k in KIND]))
    A, new, C, N = ideas_assets.daily(d), np.r_[False, d.year[1:] != d.year[:-1]], {}, {}
    for v in R["pre"]["out"]:
        x = [R[k]["out"][v][0].astype(np.float64) for k in KIND]
        x[1] = x[1] * x[0][:, -1:]
        x[2] = x[2] * x[1][:, -1:]
        C[v], N[v] = np.concatenate(x, axis=1), sum(w * R[k]["out"][v][1] for w, k in zip((3 / 19, 6 / 19, 10 / 19), KIND))
    for way in ("现在", "三条都改"):
        for T in CAPS:
            for name, mix in HALFS.items():
                C[(name, way, T)] = mixed(C[("股票那一半", way, T)], [.5, *mix.values()], A[list(mix)].values, new)
            for n in (3, 5, 10):
                C[(f"新方案 {n} 只", way, T)], N[(f"新方案 {n} 只", way, T)] = mixed(C[(f"机器 {n} 只", way, T)], [2 / 3, 1 / 6, 1 / 6], A[["标普500", "黄金"]].values, new), N[(f"机器 {n} 只", way, T)]
    j = np.flatnonzero(d.year == 2026)
    Q = {}
    for v, c in C.items():
        if v[0] in ("股票那一半", "机器 3 只", "机器 5 只", "机器 10 只"):
            continue
        z = [IR.seg(c, d, *h) for h in ((2008, 2026), *HALF)]
        Q[v] = dict(all=float(med(z[0][0])), dd=float(med(z[0][1])), a1=float(med(z[1][0])), d1=float(med(z[1][1])), a2=float(med(z[2][0])), d2=float(med(z[2][1])), y=float(med(c[:, j[-1]] / c[:, j[0] - 1] - 1)),
                    lo=float(np.quantile(z[0][0], .1)), hi=float(np.quantile(z[0][0], .9)), lo1=float(np.quantile(z[1][0], .1)), lo2=float(np.quantile(z[2][0], .1)), n=float(N.get(v, 0)), z=z)
    show_ = [("机器选股", "三条都改"), ("新方案 3 只", "三条都改"), ("机器选股", "现在"), ("新方案 3 只", "现在")] + [(a, "现在") for a in ("独立思考", "C 横盘放量", "A 低波回调", "一半股票一半分散", "A 加简单做法", "两策略组合", "一半股票一半国债", "B 调整转阳", "三策略组合", "简单做法", "静水回踩", "压舱石")]
    lab = lambda a, w: a + ("（三条都改）" if w == "三条都改" else "（规则不改）" if a.startswith(("机器", "新方案")) else "")  # noqa: E731
    for t, k, g in (("2008–2026", "all", "dd"), ("2017–2026", "a2", "d2"), ("2008–2016", "a1", "d1")):
        print(f"\n{t}：年化 / 最大回撤\n| 做法 | " + " | ".join(f"{T // 10000} 万" for T in CAPS) + " |\n" + "| --- " * (len(CAPS) + 1) + "|")
        for a, w in show_:
            print(f"| {lab(a, w)} | " + " | ".join(f"{Q[(a, w, T)][k]:+.1%} / {Q[(a, w, T)][g]:.0%}".replace("-", "−") for T in CAPS) + " |")
    print("\n新方案（三条都改）拿几只：年化 / 回撤（最差一成~最好一成的年化），一年买几次")
    for T in CAPS:
        print(f"  {T // 10000:>2} 万  " + " ‖ ".join(f"{n} 只 {q['all']:+.1%}/{q['dd']:.0%}（{q['lo']:+.1%}~{q['hi']:+.1%}）08–16 {q['a1']:+.1%}/{q['d1']:.0%} 17–26 {q['a2']:+.1%}/{q['d2']:.0%} 买 {q['n']:.0f}" for n in (3, 5, 10) for q in [Q[(f"新方案 {n} 只", "三条都改", T)]]))
        b = Q[("新方案 3 只", "三条都改", T)]
        for n in (5, 10):
            q = Q[(f"新方案 {n} 只", "三条都改", T)]
            da, dd, lo = [float(med(x[0] - y[0])) for x, y in zip(q["z"][1:], b["z"][1:])], [float(med(x[1] - y[1])) for x, y in zip(q["z"][1:], b["z"][1:])], [q["lo1"] - b["lo1"], q["lo2"] - b["lo2"]]
            ok = min(da) >= -.005 and (min(dd) >= .03 or min(lo) >= .01)
            print(f"        {n} 只比 3 只：年化差 {da[0]:+.1%}、{da[1]:+.1%}；回撤差 {dd[0]:+.1%}、{dd[1]:+.1%}；最差一成的年化差 {lo[0]:+.1%}、{lo[1]:+.1%}  {'→ 够条件，可以多拿' if ok else ''}")
    # 只买主板 / 50 万时不买科创板
    R = {k: pd.read_pickle(OUT / f"boards_{k}.pkl")["out"] for k in KIND}
    B = {}
    for v in R["pre"]:
        x = [R[k][v].astype(np.float64) for k in KIND]
        x[1] = x[1] * x[0][:, -1:]
        x[2] = x[2] * x[1][:, -1:]
        c, (a, _, T, board) = np.concatenate(x, axis=1), v
        for name, c in [(n, mixed(c, [.5, *m.values()], A[list(m)].values, new)) for n, m in HALFS.items()] if a == "股票那一半" else [(a.replace("机器 ", "新方案 "), mixed(c, [2 / 3, 1 / 6, 1 / 6], A[["标普500", "黄金"]].values, new))] if a.startswith("机器 ") else [(a, c)]:
            z = [IR.seg(c, d, *h) for h in ((2008, 2026), *HALF)]
            B[(name, T, board)] = dict(all=float(med(z[0][0])), dd=float(med(z[0][1])), a1=float(med(z[1][0])), d1=float(med(z[1][1])), a2=float(med(z[2][0])), d2=float(med(z[2][1])), y=float(med(c[:, j[-1]] / c[:, j[0] - 1] - 1)))
    for t, k, g in (("2008–2026", "all", "dd"), ("2017–2026", "a2", "d2")):
        print(f"\n只买主板（没开创业板、科创板权限），{t}：年化 / 最大回撤\n| 做法 | " + " | ".join(f"{T // 10000} 万" for T in CAPS) + " |\n" + "| --- " * (len(CAPS) + 1) + "|")
        for a, w in [x for x in show_ if not (x[0].startswith(("机器", "新方案")) and x[1] == "现在")]:
            q = [Q[(a, w, CAPS[0])]] + [B[(a, T, "只买主板")] for T in CAPS[1:]]
            print(f"| {lab(a, w)} | " + " | ".join(f"{x[k]:+.1%} / {x[g]:.0%}".replace("-", "−") for x in q) + " |")
    print("\n50 万：能买科创板 → 不买科创板（2008–2026、2017–2026 年化）")
    for a, w in [x for x in show_ if not (x[0].startswith(("机器", "新方案")) and x[1] == "现在")]:
        x, y = Q[(a, w, 500000)], B[(a, 500000, "不买科创板")]
        print(f"   {lab(a, w):<16} {x['all']:+.1%} → {y['all']:+.1%}；{x['a2']:+.1%}/{x['d2']:.0%} → {y['a2']:+.1%}/{y['d2']:.0%}")
    for q in Q.values():
        q.pop("z")
    pd.to_pickle(dict(Q=Q, B=B), OUT / "caps_sum.pkl")
    f = lambda q: {k: round(q[k], 6) for k in ("all", "dd", "a1", "d1", "a2", "d2", "y")}  # noqa: E731
    (bm.ROOT / "reports" / "capital_rows.json").write_text(json.dumps(dict(date="2027-01-02", caps=list(CAPS), rows=[dict(name=lab(a, w).replace("新方案 3 只", "新方案"), by=[f(Q[(a, w, T)]) for T in CAPS]) for a, w in show_],
                                                                     main=[dict(name=lab(a, w).replace("新方案 3 只", "新方案"), by=[f(Q[(a, w, CAPS[0])])] + [f(B[(a, T, "只买主板")]) for T in CAPS[1:]]) for a, w in show_ if not (a.startswith(("机器", "新方案")) and w == "现在")]), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    cmd, arg = sys.argv[1], sys.argv[2:]
    {"abc": abc, "lists": lists, "run": run, "show": show, "write": write, "caps": caps, "boards": boards, "capshow": capshow}[cmd](*arg)
