"""以场外资金为主的选股办法：个股资金组合、行业 ETF 资金选行业、宽基 ETF 大额申购日买入。

    python scripts/flow_pick.py stock      # 11 个资金指标排列组合 + 对其他因子的增量
    python scripts/flow_pick.py sector     # 行业 ETF 资金 → 行业强弱
    python scripts/flow_pick.py support    # 宽基 ETF 大额申购日
    python scripts/flow_pick.py mine       # 把"主力流入最多"当排雷条件
需要先有 combo_search.py prep、short_factors.py prep、flow_test.py prep 的缓存。
股票池、成本、调仓办法同 scripts/combo_search.py（不含创业板、ST、净水回踩因子池；前 20 名等权；一买一卖 0.3%）。
"""
from __future__ import annotations

import itertools
import multiprocessing as mp
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import combo_search as cs  # noqa: E402
import flow_test as ft  # noqa: E402

np.seterr(all="ignore")
PY = 244 / cs.STEP
W = {}


def q1(x):
    return f"{x * 100:+.1f}%"


def ann(a):
    return np.exp(np.log1p(a).mean(-1) * PY) - 1


def dd(a):
    c = np.cumprod(1 + a)
    return (c / np.maximum.accumulate(c) - 1).min()


def flow_fx(F, S):
    """每天的资金指标（未定方向）。"""
    val, C = pd.DataFrame(S["fx"]["今日成交额"]), pd.DataFrame(S["C"])
    B, N = pd.DataFrame(F["BIG"]), pd.DataFrame(F["NET"])
    r = pd.DataFrame(S["r"])
    sm = lambda x, k: x.rolling(k, min_periods=max(1, int(k * .7))).sum()  # noqa: E731
    v5, v20 = sm(val, 5), sm(val, 20)
    fx = {"主力净流入5日": sm(B, 5) / v5, "主力净流入20日": sm(B, 20) / v20, "资金净流入20日": sm(N, 20) / v20,
          "散户净流入20日": sm(N - B, 20) / v20, "主力进散户出20日": (sm(B, 20) - sm(N - B, 20)) / v20, "主力流入加速": sm(B, 5) / v5 - sm(B, 20) / v20,
          "主力流入天数20日": (B > 0).astype(float).where(B.notna()).rolling(20, min_periods=14).mean()}
    old = ft.stock_fx(F, S)
    fx["主力流入但股价跌"] = pd.DataFrame(old["主力流入但股价跌 20日"])
    x = B / val
    a, b = r.where(x.notna()), x.where(r.notna())
    m = lambda z: z.rolling(20, min_periods=14).mean()  # noqa: E731
    fx["涨跌和主力同步度"] = (m(a * b) - m(a) * m(b)) / (a.rolling(20, min_periods=14).std(ddof=0) * b.rolling(20, min_periods=14).std(ddof=0))
    fx["融资余额变化20日"] = pd.DataFrame(old["融资余额变化 20日(沪市)"])
    fx["融资余额/日成交"] = pd.DataFrame(old["融资余额/日成交(沪市)"])
    return {k: v.values for k, v in fx.items()}


def _job(a):
    fs, us = a
    x = sum(W["X"][f] for f in fs)
    res = []
    for m, b in us:
        s = np.where(W["UU"][(m, b)], x, -np.inf)
        s = np.where(np.isfinite(s), s, -np.inf)
        for hn, h in cs.HOLDS.items():
            o, to = cs.walk(s, W["cb"], W["R"], h)
            res.append((fs, m, b, hn, to, o))
    return res


def stock():
    t0 = time.time()
    F, S, K = pd.read_pickle(ft.BASE / "flow_cache.pkl"), pd.read_pickle(ft.BASE / "short_cache.pkl"), cs.load()
    assert list(S["codes"]) == list(K["codes"]) and (S["dates"] == K["dates"]).all()
    T, U, P_ = K["T"], K["U"], K["P"]
    fx = flow_fx(F, S)
    del S
    R = np.nan_to_num(P_[1:] / P_[:-1] - 1).astype(np.float32)
    yr = K["dates"][T[:-1]].year.values
    tr = yr < 2023
    b = np.array([R[i][U[i] & K["canbuy"][i]].mean() for i in range(len(R))])
    X = {}
    print("一、单个资金指标（前 20 名、20 天、不排雷；方向按训练期定）")
    for k, a in fx.items():
        z = pd.DataFrame(np.where(U, a[T], np.nan)).rank(axis=1, pct=True).values.astype(np.float32)
        z = np.where(np.isfinite(z), z, np.where(U, .5, np.nan)).astype(np.float32)
        o = {g: cs.walk(np.where(np.isfinite(g * z), g * z, -np.inf), K["canbuy"], R, 4)[0] for g in (1, -1)}
        g = 1 if o[1][tr].mean() > o[-1][tr].mean() else -1
        X[k] = z if g > 0 else 1 - z
        print(f"{k}（{'多' if g > 0 else '少'}的好） | 年化 {q1(ann(o[g][tr]))} / {q1(ann(o[g][~tr]))} | 反过来买 {q1(ann(o[-g][tr]))} / {q1(ann(o[-g][~tr]))}")
    print(f"股票池平均（不扣成本） {q1(ann(b[tr]))} / {q1(ann(b[~tr]))}")
    base = {"量价+成交额+扣非": ["量价相关(20日)", "成交额", "扣非改善"], "成交额+低PB+冷清": ["成交额", "低PB", "冷清度(波动/成交额)"],
            "成交额": ["成交额"], "低换手+低波动": ["20日换手", "20日波动"], "20日跌幅+扣非": ["20日涨幅", "扣非改善"]}
    for k in {f for v in base.values() for f in v}:
        X[k] = K["X"][k]
    col = U.any(0)
    W.update(X={k: v[:, col] for k, v in X.items()}, cb=K["canbuy"][:, col], R=R[:, col],
             UU={(m, x): cs.universe(K, m, cs.BLUE[x])[:, col] for m in cs.MINE for x in cs.BLUE})
    us = list(W["UU"])
    combos = [c for n in (1, 2, 3) for c in itertools.combinations(fx, n)]
    add = [(tuple(v), us[:1] + us[-1:]) for v in base.values()] + [(tuple(v) + (f,), us[:1] + us[-1:]) for v in base.values() for f in fx]
    with mp.get_context("fork").Pool(4) as p:
        rs = [x for r in p.imap_unordered(_job, [(c, us) for c in combos], chunksize=3) for x in r]
        ra = [x for r in p.imap(_job, add, chunksize=3) for x in r]
    Y = np.stack([r[5] for r in rs])
    M = pd.DataFrame([(" + ".join(r[0]), len(r[0]), *r[1:5]) for r in rs], columns="指标 个数 排雷 蓝筹 持有 换手".split())
    ir = lambda y, w: (y[:, w] - b[w]).mean(1) / (y[:, w] - b[w]).std(1) * PY ** .5  # noqa: E731
    M["训"], M["验"], M["训IR"], M["验IR"] = ann(Y[:, tr]), ann(Y[:, ~tr]), ir(Y, tr), ir(Y, ~tr)
    M["回撤"] = [dd(y) for y in Y]
    print(f"\n二、只用资金指标：{len(M)} 种组合  {time.time() - t0:.0f}s")
    print(f"两段都赚钱 {((M.训 > 0) & (M.验 > 0)).mean():.0%}；两段都跑赢股票池 {((M.训 > ann(b[tr])) & (M.验 > ann(b[~tr]))).mean():.0%}；训练 / 验证排名相关 {M.训IR.rank().corr(M.验IR.rank()):+.2f}")
    D = M.sort_values("训IR", ascending=False)
    for x in D.head(8).itertuples():
        print(f"{x.指标} | {x.排雷} | {x.蓝筹} | {x.持有} | 训{q1(x.训)} 验{q1(x.验)} 回撤{q1(x.回撤)}")
    print(f"训练前 50 名：训练 {q1(D.head(50).训.mean())} → 验证 {q1(D.head(50).验.mean())}（全部组合平均 {q1(M.验.mean())}，股票池 {q1(ann(b[~tr]))}）")
    wf = {k: [] for k in ("第1名", "前20名平均", "全部组合平均", "股票池")}
    for y in range(2020, 2027):
        o = np.argsort(-ir(Y, yr < y))
        w = yr == y
        for k, z in (("第1名", Y[o[0], w]), ("前20名平均", Y[o[:20]][:, w].mean(0)), ("全部组合平均", Y[:, w].mean(0)), ("股票池", b[w])):
            wf[k].append(z)
    for k, z in wf.items():
        z = np.concatenate(z)
        print("逐年滚动 2020–2026", k, "年化", q1(ann(z)), "回撤", q1(dd(z)))
    print("\n三、在已有因子上加一个资金指标，年化变化（训 / 验，3 种持有 × 2 种排雷的平均）")
    A = pd.DataFrame([(r[0], r[1], r[3], ann(r[5][tr]), ann(r[5][~tr])) for r in ra], columns="f m h a b".split())
    G = A.groupby("f")[["a", "b"]].mean()
    ok = tot = 0
    for bn, bf in base.items():
        g0 = G.loc[[tuple(bf)]].iloc[0]
        o = []
        for f in fx:
            g = G.loc[[tuple(bf) + (f,)]].iloc[0]
            u, v = g.a - g0.a, g.b - g0.b
            tot += 1
            ok += u > 0 and v > 0
            o.append(f"{f} {q1(u)}/{q1(v)}{' ✓' if u > 0 and v > 0 else ''}")
        print(f"{bn}（{q1(g0.a)}/{q1(g0.b)}）：" + "；".join(o))
    print(f"两段都变好 {ok}/{tot}")


SEC = {"电子": "半导|芯|电子|集成", "非银金融": "券商|证券|保险|非银", "医药生物": "医药|医疗|创新药|生物|药|疫苗", "食品饮料": "酒|食品|饮料", "银行": "银行", "煤炭": "煤炭", "有色金属": "有色|稀土|稀金|矿业|黄金股",
       "国防军工": "军工|国防|航空|航天|卫星", "电力设备": "新能|光伏|电池|电网|储能|碳中和", "通信": "通信|5G|电信", "计算机": "计算机|软件|云计算|大数据|信创|人工|AI|金融科技", "传媒": "传媒|游戏|影视",
       "房地产": "地产", "钢铁": "钢铁", "基础化工": "化工", "农林牧渔": "农业|养殖|畜牧|粮食", "家用电器": "家电", "汽车": "汽车|智能车|智车", "公用事业": "电力|公用|绿电", "机械设备": "机械|机器人|机床|工业母机", "建筑材料": "建材", "交通运输": "交运|运输|物流", "石油石化": "石化|油气|能源化"}


def sector():
    import json
    S = pd.read_pickle(ft.BASE / "short_cache.pkl")
    dates, ind = S["dates"], S["ind"]
    d, nm = ft.etf_long()
    V = d.pivot_table(index="date", columns="code", values="vol").reindex(dates)
    PX = pd.DataFrame({f.stem: pd.Series({pd.Timestamp(a): b for a, b in json.loads(f.read_text())}, dtype=float) for f in (ft.DIR / "price").glob("*.json")}).reindex(dates).ffill()
    c = [x for x in V if x in PX]
    V, PX = V[c], PX[c]
    r1 = V / V.shift(1)
    sp = pd.DataFrame(False, index=V.index, columns=c)
    for k in (-1, 0, 1, 2):
        q = PX.shift(-k) / PX.shift(-k + 1)
        sp |= ((r1 > 1.25) | (r1 < .8)) & ((q > 1.25) | (q < .8)) & ((r1 * q - 1).abs() < .3)
    fl = ((V - V.shift(1)) * PX).where(~sp & (V.shift(1) > 0) & (r1 < 5), 0.0)
    au = V * PX
    mp_ = {}
    for x in c:
        if ft.BROAD.search(nm[x]) and not re.search("半导|芯|医|能", nm[x]):
            continue
        for s, pat in SEC.items():
            if re.search(pat, nm[x]):
                mp_.setdefault(s, []).append(x)
                break
    print("行业对应的 ETF 数：", {k: len(v) for k, v in mp_.items()})
    I = pd.DataFrame({s: np.nanmean(np.where(S["Ucnt"][:, ind == s], S["r"][:, ind == s], np.nan), 1) for s in mp_}, index=dates).fillna(0)
    cum = np.log1p(I).cumsum()
    rows = []
    for k in (5, 20, 60):
        FL = pd.DataFrame({s: fl[x].sum(axis=1).rolling(k).sum() / au[x].sum(axis=1).shift(k).where(lambda z: z > 2e4) for s, x in mp_.items()}).shift(1)      # 规模 ≥ 2 亿元才算
        for h in (5, 20):
            fw = np.exp(cum.shift(-h - 1) - cum.shift(-1)) - 1
            ex = fw.sub(fw.where(FL.notna()).mean(axis=1), axis=0)
            rk = FL.rank(axis=1, pct=True).where(FL.notna().sum(axis=1) >= 9)
            o = []
            for a, b in (("2019", "2022"), ("2023", "2026")):
                hi, lo = ex.where(rk > .75).mean(axis=1).loc[a:b].iloc[::h].dropna(), ex.where(rk <= .25).mean(axis=1).loc[a:b].iloc[::h].dropna()
                o.append((hi.mean(), hi.mean() / hi.std() * len(hi) ** .5, lo.mean(), lo.mean() / lo.std() * len(lo) ** .5, len(hi)))
            rows.append((k, h, o))
    print("行业 ETF 资金流入最多 / 流出最多的 1/4 行业，之后比有 ETF 的行业平均多赚（2019–2022 / 2023 至今，不扣成本）")
    for k, h, o in rows:
        print(f"看 {k} 日资金，持有 {h} 天 | 流入最多 {ft.P(o[0][0])} t{o[0][1]:.1f} / {ft.P(o[1][0])} t{o[1][1]:.1f} | 流出最多 {ft.P(o[0][2])} t{o[0][3]:.1f} / {ft.P(o[1][2])} t{o[1][3]:.1f} | {o[0][4]}+{o[1][4]} 期")


def support():
    F, K, fwd = ft.ctx()
    M = F["M"]
    n, s0, sp = len(K["dates"]), K["s0"], K["sp"]
    ix = pd.read_parquet(ROOT / "data/meta/index.parquet").set_index("date")["close"]
    ix.index = pd.to_datetime(ix.index)
    ix = ix.reindex(K["dates"]).ffill().values
    sc = ft.tops(K)
    x = (M["宽基ETF净申购"] / M["全市场成交额"]).shift(1)
    pc = ft.pct250(x).values
    m5 = pd.Series(np.log1p(np.nan_to_num(K["mk"]))).rolling(5).sum().values
    S = {"申购额是过去一年最高的 1%": pc >= .99, "最高的 2%": pc >= .98, "最高的 5%": pc >= .95, "最高的 10%": pc >= .90,
         "最高的 5%，且市场 5 天跌 ≥3%": (pc >= .95) & (m5 <= -.03), "最高的 5%，且市场 5 天没跌": (pc >= .95) & (m5 > 0), "跌停 ≥50 家（对照）": K["ndt"] >= 50}
    for h in (10, 20):
        fw = np.full(n, np.nan)
        fw[: n - h - 1] = ix[h + 1:] / ix[1: n - h] - 1
        y = np.full_like(K["C"], np.nan)
        y[: n - h] = K["C"][h:] / K["O"][1: n - h + 1] - 1
        w = np.arange(n)
        print(f"\n持有 {h} 天。平时：沪深300 {ft.P(np.nanmean(fw[(w >= s0) & (w < sp)]))} / {ft.P(np.nanmean(fw[sp:]))}，全市场等权 {ft.P(np.nanmean(fwd[h][(w >= s0) & (w < sp)]))} / {ft.P(np.nanmean(fwd[h][sp:]))}")
        for k, g in S.items():
            e, nx = [], s0
            for t in np.flatnonzero(g):
                if t >= nx and t + h + 1 < n:
                    e.append(t)
                    nx = t + h
            e = np.array(e)
            z = np.array([np.nanmean(y[t, (lambda j: j[np.argsort(-sc[t, j])[:20]])(np.flatnonzero(np.isfinite(sc[t]) & K["can"][t]))]) - .003 for t in e])
            a, b = e < sp, e >= sp
            f = lambda v, m: f"{ft.P(np.nanmean(v[m]))} 胜{(v[m] > 0).mean():.0%} t{np.nanmean(v[m]) / np.nanstd(v[m], ddof=1) * m.sum() ** .5:.1f}" if m.sum() > 3 else "少"  # noqa: E731
            print(f"{k} | {a.sum()}+{b.sum()}次 | 沪深300 {f(fw[e], a)} / {f(fw[e], b)} | 全市场 {f(fwd[h][e], a)} / {f(fwd[h][e], b)} | 独立思考的选股 {f(z, a)} / {f(z, b)}")


def mine():
    import js_opt as jo
    import panic as pn
    import short_factors as sf
    import small_account as sa
    import yaml
    from anchor_vs_js import stats
    F, K, _ = ft.ctx()
    fx = flow_fx(F, K)
    U, s0, sp, n = K["U"], K["s0"], K["sp"], len(K["dates"])
    pct = {k: pd.DataFrame(np.where(K["Ucnt"], fx[k], np.nan)).rank(axis=1, pct=True).values for k in ("主力净流入5日", "主力净流入20日", "资金净流入20日")}
    y = np.full_like(K["C"], np.nan)
    y[: n - 20] = K["C"][20:] / K["O"][1: n - 19] - 1
    print("一、之后 20 天：命中的比其余少赚多少（按天平均，训 / 验）；亏超 20% 的比例。股票池全部 / 只看没有热度雷的")
    for k, z in pct.items():
        for c in (.95, .90, .80):
            o = []
            for lab, base in (("全部", U & K["can"]), ("非热门", U & K["can"] & ~K["hot"])):
                d, a = np.full(n, np.nan), np.zeros(4)
                for t in range(s0, n - 20, 2):
                    j = np.flatnonzero(base[t] & np.isfinite(y[t]))
                    h = z[t, j] > c
                    if h.sum() > 5:
                        v = y[t, j]
                        d[t] = v[h].mean() - v[~h].mean()
                        a += [(v[h] < -.2).sum(), h.sum(), (v[~h] < -.2).sum(), (~h).sum()]
                u, w = d[s0:sp:2], d[sp::2] if (sp - s0) % 2 == 0 else d[sp + 1::2]
                o.append(f"{lab} {ft.P(np.nanmean(u))} t{sf.tv(u, 10):.1f} / {ft.P(np.nanmean(w))} t{sf.tv(w, 10):.1f}，{a[0] / a[1]:.1%} 对 {a[2] / a[3]:.1%}")
            print(f"{k} 最高 {1 - c:.0%} | " + " | ".join(o))
    J = jo.load()
    V = {"现在的规则": J["full"]} | {f"排除 {k} 最高 {1 - c:.0%}": J["full"] & ~(z > c) for k, z in pct.items() for c in (.9, .8)}
    sa.G.update(J["D"])
    sa.G.update(V)
    sd = K["dates"][s0:]
    jobs = [(k, 5, i) for k in V for i in range(100)]
    with mp.get_context("fork").Pool(4) as p:
        rs = p.map(sa.run_one, jobs, chunksize=25)
    Q = pd.DataFrame([dict(k=a[0], **stats(pd.Series(r[0], index=sd))) for a, r in zip(jobs, rs)]).groupby("k", sort=False).median()
    print("\n二、净水回踩 5 只账户")
    for k, q in Q.iterrows():
        print(f"{k} | 训{q1(q.train)} 验{q1(q.valid)} 全{q1(q.cagr)} 回撤{q1(q.mdd)} | {jo.line(jo.met(J, V[k]))}")
    ev = np.array(pn.ep_dates(K["ndt"] >= 50, s0, n, 10))
    pools = {}
    rules = {"现在的规则": np.zeros_like(U)} | {f"排除 {k} 最高 {1 - c:.0%}": z > c for k, z in pct.items() for c in (.9, .8)} | {
        f"用 {k} 最高 20% 代替热度排雷": None for k in pct}
    for k, bad in rules.items():
        if bad is None:
            z = pct[k.split(" ")[1]]
            sc = np.where(U & ~K["js"] & ~K["blue"] & ~K["lossy"] & ~(z > .8), K["score"], -np.inf)
        else:
            sc = np.where(bad, -np.inf, ft.tops(K))
        M = np.zeros_like(U)
        for t in ev:
            j = np.flatnonzero(np.isfinite(sc[t]))
            M[t, j[np.argsort(-sc[t, j], kind="stable")[:20]]] = True
        pools[k] = M
    bc = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["backtest"]
    pn.G.update(O=K["O"], C=K["C"], H=K["H"], L=K["L"], T=K["T"] & np.isfinite(K["O"]), LIM=K["LIM"], pools=pools, s0=s0, bc=bc, sig=np.isin(np.arange(n), ev))
    print("\n三、独立思考 5 只账户")
    with mp.get_context("fork").Pool(4) as p:
        for k in pools:
            rs = p.map(pn.account, [(k, 10, None, None, "one", i) for i in range(100)], chunksize=25)
            q = pd.DataFrame([stats(pd.Series(r[0], index=sd)) for r in rs]).median()
            lg = np.array([z for r in rs for _, z in r[2]])
            print(f"{k} | 训{q1(q.train)} 验{q1(q.valid)} 全{q1(q.cagr)} 回撤{q1(q.mdd)} 单笔亏超15% {(lg < -.15).mean():.1%}")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
