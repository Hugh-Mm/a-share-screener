"""多空投票评分（参考加密货币看板：趋势 / 资金动能 / 情绪环境 / 位置 / 大资金）在 A 股适不适用。

    python scripts/vote_score.py votes      # 每一票、每个大类、总分：投"多"的之后是不是真的更好
    python scripts/vote_score.py combos     # 用这些票搭新组合（方向和搭配由训练期决定，逐年滚动检验）
    python scripts/vote_score.py overlay    # 加到静水回踩、独立思考、压舱石上
每票：多 = +1，空 = −1，中性 = 0。阈值按常见用法先定好，不调参。
需要 short_factors.py prep、flow_test.py prep、combo_search.py prep、js_opt.py prep 的缓存。
"""
from __future__ import annotations

import itertools
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import flow_test as ft  # noqa: E402

np.seterr(all="ignore")
P = ft.P
GROUP = {"趋势": ["趋势", "均线", "周线"], "资金动能": ["RSI", "CVD", "OI"], "情绪环境": ["费率", "散户多空"], "位置": ["一年区间", "离60日线"], "大资金": ["大户", "ETF"]}
MARKET = ("费率", "ETF")            # 全市场同一个值，只能当时机用


def build(F, K):
    """返回 (投票 int8, 连续值百分位 float32)。"""
    C, U = pd.DataFrame(K["C"].astype(np.float64)), K["Ucnt"]
    val = pd.DataFrame(K["fx"]["今日成交额"].astype(np.float64))
    ma = lambda k: C.rolling(k, min_periods=int(k * .8)).mean()  # noqa: E731
    sm = lambda x, k: x.rolling(k, min_periods=int(k * .7)).sum()  # noqa: E731
    m20, m60, m100 = ma(20), ma(60), ma(100)
    d = C.diff()
    up, dn = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn)
    B, N = pd.DataFrame(F["BIG"]), pd.DataFrame(F["NET"])
    v20, v5 = sm(val, 20), sm(val, 5)
    pct = lambda x: x.where(U).rank(axis=1, pct=True)  # noqa: E731
    cvd, big, small = pct(sm(N, 5) / v5), pct(sm(B, 20) / v20), pct(sm(N - B, 20) / v20)
    MR = pd.DataFrame(F["MR"])
    row = np.flatnonzero(np.isfinite(F["MR"]).any(1))
    W = MR.iloc[row]
    oi = (W / W.shift(4) - 1).reindex(range(len(MR))).ffill(limit=8).shift(1)
    r20 = C / C.shift(20) - 1
    hi, lo = pd.DataFrame(K["H"]).rolling(250, min_periods=120).max(), pd.DataFrame(K["L"]).rolling(250, min_periods=120).min()
    rg, d60 = (C - lo) / (hi - lo), C / m60 - 1
    I = ft.indicators(F["M"])
    fee, etf = ft.pct250(I["融资买入占比 5日"]).values, ft.pct250(I["宽基ETF净申购 20日"]).values
    v = lambda a, b: a.fillna(False).values.astype(np.int8) - b.fillna(False).values.astype(np.int8)  # noqa: E731
    full = lambda a: np.broadcast_to(a[:, None], C.shape)  # noqa: E731
    V = {"趋势": v((C > m20) & (m20 > m60), (C < m20) & (m20 < m60)), "均线": v((C > m20) & (m20 > m20.shift(5)), (C < m20) & (m20 < m20.shift(5))),
         "周线": v((C > m100) & (m100 > m100.shift(10)), (C < m100) & (m100 < m100.shift(10))), "RSI": v(rsi >= 55, rsi <= 45),
         "CVD": v(cvd >= .7, cvd <= .3), "OI": v((oi > .05) & (r20 > 0), (oi > .05) & (r20 < 0)), "费率": full((fee <= .2).astype(np.int8) - (fee >= .8).astype(np.int8)),
         "散户多空": v(small <= .2, small >= .8), "一年区间": v(rg <= .2, rg >= .8), "离60日线": v(d60 <= -.15, d60 >= .20), "大户": v(big >= .8, big <= .2),
         "ETF": full((etf >= .8).astype(np.int8) - (etf <= .2).astype(np.int8))}
    X = {"趋势": pct(m20 / m60 - 1), "均线": pct(C / m20 - 1), "周线": pct(C / m100 - 1), "RSI": pct(rsi), "CVD": cvd, "OI": pct(oi * np.sign(r20)), "散户多空": 1 - small,
         "一年区间": 1 - pct(rg), "离60日线": 1 - pct(d60), "大户": big}
    return V, {k: x.values.astype(np.float32) for k, x in X.items()}


def votes():
    import short_factors as sf
    F, K, _ = ft.ctx()
    V, _ = build(F, K)
    U, cb, s0, sp, n = K["U"], K["can"], K["s0"], K["sp"], len(K["dates"])
    y20 = np.full_like(K["C"], np.nan)
    y20[: n - 20] = K["C"][20:] / K["O"][1: n - 19] - 1
    Y = {5: K["fw"][5], 20: y20}
    S = dict(V)
    for g, m in GROUP.items():
        S[f"【{g}】合计"] = np.sum([V[k] for k in m], 0)
    S["总分"] = np.sum(list(V.values()), 0)
    print("投多的股票 − 投空的股票，之后的收益差（按天平均；市场级的费率、ETF 用当天全市场收益对比）。训练 / 验证")
    for k, x in S.items():
        o = []
        for h, y in Y.items():
            D = np.full((n, 2), np.nan)
            for t in range(s0, n - h):
                j = np.flatnonzero(U[t] & cb[t] & np.isfinite(y[t]))
                a, z = x[t, j], y[t, j]
                m = z.mean() if k not in MARKET else 0
                for q, w in enumerate((a >= (4 if k == "总分" else 2 if "合计" in k and k != "【位置】合计" else 1), a <= (-4 if k == "总分" else -2 if "合计" in k and k != "【位置】合计" else -1))):
                    if w.sum() >= 15:
                        D[t, q] = z[w].mean() - m
            c = []
            for a, b in ((s0, sp), (sp, n)):
                L, R_ = D[a:b, 0], D[a:b, 1]
                if k in MARKET:
                    c.append(f"多{P(np.nanmean(L))} 空{P(np.nanmean(R_))}")
                else:
                    c.append(f"{P(np.nanmean(L - R_))} t{sf.tv(L - R_, h):.1f}（多{P(np.nanmean(L))} 空{P(np.nanmean(R_))}）")
            o.append(f"{h}天 {c[0]} / {c[1]}")
        q = x[s0:][U[s0:]]
        print(f"{k} [多{(q > 0).mean():.0%} 空{(q < 0).mean():.0%}] | " + " | ".join(o))


W = {}


def _job(a):
    import combo_search as cs
    c, us = a
    x = sum(g * W["X"][k] for k, g in c)
    o = []
    for m in us:
        s = np.where(W["UU"][m], x, -np.inf)
        s = np.where(np.isfinite(s), s, -np.inf)
        for hn, h in cs.HOLDS.items():
            y, _ = cs.walk(s, W["cb"], W["R"], h)
            o.append((c, m, hn, y))
    return o


def combos():
    import combo_search as cs
    from flow_pick import ann, dd, q1, PY
    t0 = time.time()
    F, S, K = pd.read_pickle(ft.BASE / "flow_cache.pkl"), pd.read_pickle(ft.BASE / "short_cache.pkl"), cs.load()
    assert (S["dates"] == K["dates"]).all() and list(S["codes"]) == list(K["codes"])
    V, X = build(F, S)
    T, U, P_ = K["T"], K["U"], K["P"]
    del S
    R = np.nan_to_num(P_[1:] / P_[:-1] - 1).astype(np.float32)
    col = U.any(0)
    f = lambda x: np.where(np.isfinite(x[T]), x[T], .5)[:, col].astype(np.float32) - .5  # noqa: E731
    X = {k: f(x) for k, x in X.items()}
    XG = {f"[{g}]": np.mean([X[k] for k in m if k in X], 0) for g, m in GROUP.items()}
    ext = {k: K["X"][k][:, col] - .5 for k in ("低PB", "20日换手", "20日波动", "成交额", "扣非改善", "量价相关(20日)")}
    W.update(X=X | XG | ext, cb=K["canbuy"][:, col], R=R[:, col], UU={m: cs.universe(K, m, False)[:, col] for m in ("不排雷", "基本面+热度")})
    yr = K["dates"][T[:-1]].year.values
    tr = yr < 2023
    b = np.array([R[i][U[i] & K["canbuy"][i]].mean() for i in range(len(R))])
    ir = lambda Y, w: (Y[:, w] - b[w]).mean(1) / (Y[:, w] - b[w]).std(1) * PY ** .5  # noqa: E731
    us = list(W["UU"])
    sets = {}
    sets["照图用（五大类都跟着多空走）"] = [tuple((g, 1) for g in XG)]
    sets["全部反着用"] = [tuple((g, -1) for g in XG)]
    sets["五大类，方向和取舍自由搭配"] = [tuple((g, s) for g, s in zip(XG, w) if s) for w in itertools.product((-1, 0, 1), repeat=5) if any(w)]
    sets["单个指标 1~3 个，方向自由"] = [tuple(zip(c, s)) for q in (1, 2, 3) for c in itertools.combinations(X, q) for s in itertools.product((-1, 1), repeat=q)]
    sets["1~2 个指标 + 1 个原有因子"] = [tuple(zip(c, s)) + ((e, 1),) for e in ext for q in (1, 2) for c in itertools.combinations(X, q) for s in itertools.product((-1, 1), repeat=q)]
    sets["只用原有因子 1~3 个（对照）"] = [tuple((k, 1) for k in c) for q in (1, 2, 3) for c in itertools.combinations(ext, q)]
    print(f"股票池平均（不扣成本） {q1(ann(b[tr]))} / {q1(ann(b[~tr]))}；前 20 名等权，已扣成本")
    with mp.get_context("fork").Pool(4) as p:
        for lab, cc in sets.items():
            rs = [x for r in p.imap(_job, [(c, us) for c in cc], chunksize=4) for x in r]
            Y = np.stack([r[3] for r in rs])
            a, v = ann(Y[:, tr]), ann(Y[:, ~tr])
            nm = lambda i: " ".join(("+" if g > 0 else "−") + k for k, g in rs[i][0]) + f" | {rs[i][1]} | {rs[i][2]}"  # noqa: E731
            print(f"\n## {lab}：{len(Y)} 种  {time.time() - t0:.0f}s")
            if len(Y) <= 6:
                for i in range(len(Y)):
                    print(f"  {nm(i)}：训{q1(a[i])} 验{q1(v[i])} 回撤{q1(dd(Y[i]))}")
                continue
            i1, i2 = ir(Y, tr), ir(Y, ~tr)
            o = np.argsort(-i1)
            print(f"  两段都赚钱 {((a > 0) & (v > 0)).mean():.0%}；两段都跑赢股票池 {((a > ann(b[tr])) & (v > ann(b[~tr]))).mean():.0%}；训 / 验排名相关 {pd.Series(i1).rank().corr(pd.Series(i2).rank()):+.2f}")
            print(f"  训练前 20 名：训练 {q1(a[o[:20]].mean())} → 验证 {q1(v[o[:20]].mean())}，平均回撤 {q1(np.mean([dd(Y[i]) for i in o[:20]]))}")
            for i in o[:4]:
                print(f"    {nm(i)}：训{q1(a[i])} 验{q1(v[i])} 回撤{q1(dd(Y[i]))}")
            wf = []
            for y in range(2020, 2027):
                wf.append(Y[np.argsort(-ir(Y, yr < y))[:20]][:, yr == y].mean(0))
            wf = np.concatenate(wf)
            w = yr >= 2020
            print(f"  逐年滚动（每年用以前数据挑前 20 种）2020–2026：年化 {q1(ann(wf))} 回撤 {q1(dd(wf))}；全部平均 {q1(ann(Y[:, w].mean(0)))}；股票池 {q1(ann(b[w]))}")


def overlay():
    import js_opt as jo
    import panic as pn
    import small_account as sa
    import yaml
    from anchor_vs_js import stats
    from factor_portfolio import composite, simulate
    F, K, _ = ft.ctx()
    V, X = build(F, K)
    G = dict(V)
    for g, m in GROUP.items():
        G[f"【{g}】"] = np.sum([V[k] for k in m], 0)
    G["总分"] = np.sum(list(V.values()), 0)
    s0, sp, n = K["s0"], K["sp"], len(K["dates"])
    sd = K["dates"][s0:]
    bc = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["backtest"]
    rules = {}
    for k, x in G.items():
        t = 3 if k == "总分" else 1
        rules[f"{k}：排除空"] = x > -t
        rules[f"{k}：排除多"] = x < t
    q1 = lambda x: P(x, 1)  # noqa: E731

    def table(lab, res):
        ref = res["现在的规则"]
        print(f"\n## {lab}  现在：训{q1(ref[0])} 验{q1(ref[1])} 全{q1(ref[2])} 回撤{q1(ref[3])}")
        for k, r in res.items():
            if k != "现在的规则":
                ok = r[0] > ref[0] and r[1] > ref[1] and r[3] >= ref[3] - .001
                print(f"  {k} | 训{q1(r[0])} 验{q1(r[1])} 全{q1(r[2])} 回撤{q1(r[3])}{' ✓' if ok else ''}")
        print("  达标（两段年化都更高、回撤不变大）：", sum(r[0] > ref[0] and r[1] > ref[1] and r[3] >= ref[3] - .001 for k, r in res.items()), "/", len(res) - 1)
    # 静水回踩
    J = jo.load()
    sa.G.update(J["D"])
    sa.G["现在的规则"] = J["full"]
    for k, m in rules.items():
        sa.G[k] = J["full"] & m
    names = ["现在的规则"] + list(rules)
    with mp.get_context("fork").Pool(4) as p:
        rs = p.map(sa.run_one, [(k, 5, i) for k in names for i in range(60)], chunksize=15)
    st = [stats(pd.Series(r[0], index=sd)) for r in rs]
    med = lambda z: tuple(np.median([s[k] for s in z]) for k in ("train", "valid", "cagr", "mdd"))  # noqa: E731
    table("静水回踩（5 只账户，60 次中位）", {k: med(st[i * 60:(i + 1) * 60]) for i, k in enumerate(names)})
    # 独立思考
    ev = np.array(pn.ep_dates(K["ndt"] >= 50, s0, n, 10))
    sc = ft.tops(K)

    def topm(s):
        M = np.zeros_like(K["U"])
        for t in ev:
            j = np.flatnonzero(np.isfinite(s[t]))
            M[t, j[np.argsort(-s[t, j], kind="stable")[:20]]] = True
        return M
    pools = {"现在的规则": topm(sc)} | {k: topm(np.where(m, sc, -np.inf)) for k, m in rules.items()}
    pn.G.update(O=K["O"], C=K["C"], H=K["H"], L=K["L"], T=K["T"] & np.isfinite(K["O"]), LIM=K["LIM"], pools=pools, s0=s0, bc=bc, sig=np.isin(np.arange(n), ev))
    with mp.get_context("fork").Pool(4) as p:
        rs = p.map(pn.account, [(k, 10, None, None, "one", i) for k in pools for i in range(60)], chunksize=15)
    st = [stats(pd.Series(r[0], index=sd)) for r in rs]
    table("独立思考（5 只账户，60 次中位）", {k: med(st[i * 60:(i + 1) * 60]) for i, k in enumerate(pools)})
    # 压舱石 20 只、小资金版 5 只
    D, w, _, cfg = sa.prepare(extra=True)
    codes = list(w["close"].columns)
    assert codes == list(K["codes"]) and (D["dates"] == K["dates"]).all()
    rb = [i for i in range(s0 - 1, n - 1) if D["is_last"][i]]
    rows = D["dates"][rb]
    for lab, hold, kr in (("压舱石 20 只", 20, 40), ("压舱石小资金版 5 只", 5, 15)):
        res = {}
        for k, m in ({"现在的规则": np.ones_like(K["U"])} | rules).items():
            u = D["univ_df"] & m
            s = composite({"turn": D["turn20_df"]}, u, rows, {"turn": -1})
            s.columns = range(len(codes)) if len(s.columns) == len(codes) else [codes.index(c) for c in s.columns]
            cv, _ = simulate(D["O"], D["C"], D["H"], D["lim"], s, rb, hold, kr / hold, bc, s0)
            z = stats(pd.Series(cv, index=sd))
            res[k] = (z["train"], z["valid"], z["cagr"], z["mdd"])
        table(lab, res)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
