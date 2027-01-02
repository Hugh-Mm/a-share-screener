"""机器选股的规则逐条删、逐条加、排列组合。方案和及格标准写在 reports/machine_rules_20270102.md 第一节（先于结果提交），这里只负责算。

    python scripts/ideas_rules.py prep full|old|pre      # 最宽的股票池上的 40 个原始指标、每条筛选条件、买前条件（先跑过 ideas.py panel）
    python scripts/ideas_rules.py lists                  # 每种股票池 / 打分改法重新训练，得到各自的名单（要 lightgbm）
    python scripts/ideas_rules.py seeds                  # 什么都不改、只换随机种子再训练两次：看训练本身的随机有多大
    python scripts/ideas_rules.py single full|old|pre a|b   # 59 种单项，每种 40 次。a = 买卖规则，b = 要重新训练的
    python scripts/ideas_rules.py grid full|old|pre      # 1536 种组合，每种 12 次（买前条件用 pick 选出的 3 条）
    python scripts/ideas_rules.py seeds_amt              # 去掉成交额门槛的名单，也换随机种子再训练两次
    python scripts/ideas_rules.py amount full|old|pre    # 补充：去掉成交额门槛是不是真的（换种子、不同门槛、成交更贵、和止盈搭配）
    python scripts/ideas_rules.py again full|old|pre     # 补充：把过关的几条也放进去，重排 576 种组合
    python scripts/ideas_rules.py three full|old|pre     # 参照：三策略组合，同一口径
    python scripts/ideas_rules.py whole                  # 整个组合（机器 2/3 + 标普、黄金）改前改后
    python scripts/ideas_rules.py write                  # 网页测试区的 json 和报告里的表
    python scripts/ideas_rules.py show                   # 汇总单项；show2 汇总组合；show3、show4 止盈的复核；show5 成交额门槛的复核；show6 重排的 576 种
口径和 ideas.py 一样，只是拿 3 只、股票部分 3.33 万。
"""
from __future__ import annotations

import itertools
import json
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd
import yaml

import capital_tiers as ct
import ideas
from oos_fetch import DIR
from screener import fundpanel, store

KIND, CAP, SLOTS = ("pre", "old", "full"), 100000 / 3, 3
OUT = DIR / "rules"
FEATS = list(ideas.FEAT)
GROUP = {"涨跌走势": [k for k in FEATS if k.startswith(("涨幅", "离均线", "离年", "隔夜", "日内"))], "波动": [k for k in FEATS if k.startswith(("波动", "最大单日", "偏度", "振幅"))],
         "换手成交": [k for k in FEATS if k.startswith(("换手", "量价", "冲击"))], "涨跌停次数": ["涨停次数20", "跌停次数20"], "规模股价": ["流通市值", "总市值", "股价"],
         "估值": ["净资产比市值", "盈利比市值", "营收比市值", "净资产回报"], "业绩改善": ["扣非改善", "扣非改善加速", "营收增速"]}
POOL = ("ST", "成交额", "流通市值", "连续亏损", "解禁")
FLOOR = (300, 500, 1000, 2000, 3000, 5000)
ASK = ("股价≥3", "股价≥5", "没有跌停", "没有涨停", "四季盈利", "业绩改善", "5日线上", "20日线上", "没大跌", "市值≥30亿", "市值≥50亿", "低换手", "低波动", "行业只买1只", "行业强", "连续两周")


# ---------------------------------------------------------------- 数据

def prep(kind):
    t0 = time.time()
    K, D, codes, d, qfq, has, c, F = ideas.base(kind)
    X, wk, n = ideas.X, np.array(ideas.X["wk"]), len(d)
    cfg = yaml.safe_load((ideas.bm.ROOT / "config.yaml").read_text(encoding="utf-8"))
    fund = fundpanel.build(d, codes, qfq, cfg)
    st = pd.read_pickle(DIR / kind / "st.pkl")
    amt20 = X["amt"].rolling(20, min_periods=10).mean().values
    b = lambda x: np.asarray(x)[wk].astype(bool)  # noqa: E731
    ok = {"ST": b(~st), "成交额": b(amt20 >= 3e7), "流通市值": b(X["fmv"].values >= 1e9), "连续亏损": b(~(fund["loss_streak"].values >= 4)), "解禁": b(~fund["unlock_bad"].fillna(False).values.astype(bool))}
    wide = (has & (np.cumsum(np.isfinite(c.values), 0) >= 60))[wk]
    mine, ref = wide & np.logical_and.reduce(list(ok.values())), K["univ"][wk]
    print(kind, f"拆开后再合起来的股票池和原来的：都有 {(mine & ref).sum():,}，只有我有 {(mine & ~ref).sum():,}，只有原来有 {(ref & ~mine).sum():,}  {time.time() - t0:.0f}s", flush=True)
    wide |= ref
    ti, ji = np.nonzero(wide)
    raw = np.empty((len(ti), len(FEATS)), np.float32)
    for i, k in enumerate(FEATS):
        v = ideas.FEAT[k](X)
        v = v.values if isinstance(v, pd.DataFrame) else np.asarray(v)
        raw[:, i] = v[wk][ti, ji]
    O = np.asarray(D["O"], dtype=np.float64)
    fut = np.full(wide.shape, np.nan)
    for a, t in enumerate(wk):
        if t + 21 < n:
            e = np.where(np.isfinite(O[t + 21]), O[t + 21], D["C"][t + 20])
            fut[a] = e / O[t + 1] - 1
    at = lambda x: (x.values if isinstance(x, pd.DataFrame) else np.asarray(x))[wk]  # noqa: E731
    col = lambda k: pd.DataFrame(raw[:, FEATS.index(k)]).set_index([ti, ji])[0].unstack().reindex(index=range(len(wk)), columns=range(len(codes))).values  # noqa: E731
    half = lambda v, low: pd.DataFrame(np.where(ref, v, np.nan)).rank(axis=1, pct=True).values <= .5 if low else pd.DataFrame(np.where(ref, v, np.nan)).rank(axis=1, pct=True).values > .5  # noqa: E731
    im = store.read_meta("industry").set_index("code")["industry"].reindex(codes)
    ind = pd.Categorical(im).codes.astype(np.int16)                                 # −1 = 没有分类（多为后来退市的）
    r20 = pd.DataFrame(np.where(ref, col("涨幅20"), np.nan))
    gm = r20.T.groupby(ind).mean().T
    gr = gm.drop(columns=[-1], errors="ignore").rank(axis=1, pct=True)
    strong = np.stack([gr[i].values >= .5 if i in gr else np.zeros(len(wk), bool) for i in ind], axis=1)
    px = at(X["raw"])
    ask = {"股价≥3": px >= 3, "股价≥5": px >= 5, "没有跌停": ~(col("跌停次数20") > 0), "没有涨停": ~(col("涨停次数20") > 0), "四季盈利": at(X["ep"]) > 0, "业绩改善": at(X["yoy"]) > 0,
           "5日线上": at(F > F.rolling(5).mean()), "20日线上": at(F > F.rolling(20).mean()), "没大跌": ~(col("涨幅20") < -.2), "市值≥30亿": at(X["tmv"]) >= 3e9, "市值≥50亿": at(X["tmv"]) >= 5e9,
           "低换手": half(col("换手20"), True), "低波动": half(col("波动20"), True), "行业强": strong}
    OUT.mkdir(exist_ok=True)
    pd.to_pickle(dict(d=d, codes=codes, wk=wk, ti=ti.astype(np.int32), ji=ji.astype(np.int32), raw=raw, fut=fut[ti, ji].astype(np.float32), ref=ref[ti, ji], ok={k: v[ti, ji] for k, v in ok.items()},
                      st=(st if isinstance(st, np.ndarray) else np.asarray(st)).astype(bool), ask={k: np.asarray(v).astype(bool) for k, v in ask.items()}, ind=ind, amt=amt20[wk].astype(np.float32)), OUT / f"prep_{kind}.pkl", protocol=4)
    print(kind, raw.shape, {k: f"{v[ref].mean():.0%}" for k, v in ask.items()}, f"{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- 重新训练

def learn(P, use, feats, step=1, parts=False, seed=1):
    """和 ideas.learn 一样的逐年滚动训练，只是股票池（use[kind] = 样本是否在池里）和指标可以换，可以几年才训练一次。返回 {名字: {kind: {t: 名单}}}。"""
    import lightgbm as lgb
    xs, ys, ds, src = [], [], [], []
    span = {"pre": ("2005", "2010"), "old": ("2011", "2016"), "full": ("2017", "2026")}
    fi = [FEATS.index(k) for k in feats]
    for q, k in enumerate(KIND):
        I, u = P[k], use[k]
        t, j = I["ti"][u], I["ji"][u]
        g = pd.DataFrame(I["raw"][u][:, fi]).replace([np.inf, -np.inf], np.nan).groupby(t)
        x = np.nan_to_num(g.rank(pct=True).values - .5).astype(np.float16).astype(np.float32)           # 先存成 float16 再用，和 ideas.panel 一样
        y = pd.Series(I["fut"][u].astype(np.float64)).groupby(t).rank(pct=True).values - .5
        day = np.array([I["d"][v] for v in I["wk"]], dtype="datetime64[ns]")[t]
        w = pd.DatetimeIndex(day).year
        keep = (w >= int(span[k][0])) & (w <= int(span[k][1]))
        xs.append(x[keep]); ys.append(y[keep].astype(np.float32)); ds.append(day[keep]); src.append(np.stack([np.full(keep.sum(), q), t[keep], j[keep]], 1))
    x, y, day, src = np.concatenate(xs), np.concatenate(ys), np.concatenate(ds), np.concatenate(src)
    yr, uq = pd.DatetimeIndex(day).year.values, np.unique(day)
    odd = np.isin(day, uq[::2])
    S = {m: np.full(len(y), np.nan, np.float32) for m in (("两个", "线性", "树") if parts else ("两个",))}
    for Y in range(2008, 2027):
        if (Y - 2008) % step == 0:
            tr = (day + np.timedelta64(36, "D") < np.datetime64(f"{Y}-01-01")) & np.isfinite(y)
            a, b = x[tr], y[tr]
            w = np.linalg.solve(a.T @ a + .01 * len(a) * np.eye(a.shape[1]) * a.var(), a.T @ b)
            g = lgb.train(ideas.LGB | dict(seed=seed), lgb.Dataset(x[tr & odd], y[tr & odd]), 300)
        te = yr == Y
        r = pd.DataFrame({"d": day[te], "a": x[te] @ w, "b": g.predict(x[te])}).groupby("d")
        ra, rb = r.a.rank(pct=True).values, r.b.rank(pct=True).values
        S["两个"][te] = ra + rb
        if parts:
            S["线性"][te], S["树"][te] = ra, rb
    out = {}
    for m, s in S.items():
        out[m] = {}
        for q, k in enumerate(KIND):
            u = (src[:, 0] == q) & np.isfinite(s)
            z = pd.DataFrame({"t": P[k]["wk"][src[u, 1]], "j": src[u, 2], "s": s[u]})
            out[m][k] = {int(t): g.sort_values("s", ascending=False, kind="stable").j.values[:400].astype(np.int32) for t, g in z.groupby("t")}
    return out


def lists():
    t0 = time.time()
    P = {k: pd.read_pickle(OUT / f"prep_{k}.pkl") for k in KIND}
    base, L = {k: P[k]["ref"] for k in KIND}, {}
    r = learn(P, base, FEATS, parts=True)
    L["现在"], L["只用线性"], L["只用树"] = r["两个"], r["线性"], r["树"]
    for k in KIND:                                                                  # 什么都不改，要和原来存的名单一样
        old = pd.read_pickle(DIR / k / "ml_list.pkl")
        same = [len(set(old[t][:30]) & set(L["现在"][k][t][:30])) for t in old]
        print(k, f"和原来的名单比：{len(old)} 周，前 30 名平均有 {np.mean(same):.1f} 只相同", f"{time.time() - t0:.0f}s", flush=True)
    for c in POOL:
        L["去掉" + c] = learn(P, {k: P[k]["ref"] | np.logical_and.reduce([v for n, v in P[k]["ok"].items() if n != c]) for k in KIND}, FEATS)["两个"]
        print("去掉", c, f"{time.time() - t0:.0f}s", flush=True)
    for g, fs in GROUP.items():
        L["去掉" + g] = learn(P, base, [f for f in FEATS if f not in fs])["两个"]
        print("去掉", g, f"{time.time() - t0:.0f}s", flush=True)
    L["3年训练一次"] = learn(P, base, FEATS, step=3)["两个"]
    pd.to_pickle(L, OUT / "lists.pkl", protocol=4)
    print("共", len(L), "套名单", f"{time.time() - t0:.0f}s")


def seeds():
    P = {k: pd.read_pickle(OUT / f"prep_{k}.pkl") for k in KIND}
    pd.to_pickle({f"重训{i}": learn(P, {k: P[k]["ref"] for k in KIND}, FEATS, seed=i)["两个"] for i in (2, 3)}, OUT / "lists_seed.pkl", protocol=4)


def seeds_amt():
    P = {k: pd.read_pickle(OUT / f"prep_{k}.pkl") for k in KIND}
    use = {k: P[k]["ref"] | np.logical_and.reduce([v for n, v in P[k]["ok"].items() if n != "成交额"]) for k in KIND}
    pd.to_pickle({f"去掉成交额·重训{i}": learn(P, use, FEATS, seed=i)["两个"] for i in (2, 3)}, OUT / "lists_amt_seed.pkl", protocol=4)


# ---------------------------------------------------------------- 账户

def account(o, run, L, M, cap=CAP):
    """一个机器选股账户。规则和 ideas.sim 里机器那份一样，多出的选项都在 o 里。run：第几次运气（起始周、拿掉哪三成股票）。"""
    G = ct.G
    O, C, H, F, lim, s0, star, gem, W = (G[k] for k in ("O", "C", "H", "F", "lim", "s0", "star", "gem", "wk"))
    SL, ST, CM, MF = o.get("slip", ct.SL), ct.ST, ct.CM, ct.MF
    n, slots, buf, every = len(O), o.get("slots", SLOTS), o.get("buf", 30), o.get("every", 4)
    sl, tp, tr, again, door, ask, one_ind = o.get("sl"), o.get("tp"), o.get("trail"), o.get("again"), o.get("door", "两条"), [M["ask"][k] for k in o.get("ask", ()) if k in M["ask"]], "行业只买1只" in o.get("ask", ())
    twice, bar, weak, pos_w, stl = "连续两周" in o.get("ask", ()), M["door"][door if door != "不买新的" else "不看"], M["weak"] if door == "不买新的" else None, M["row"], M["st"] if o.get("st") else None
    off, draw = run % 4, run // 4
    keep = None if run < 0 else M["keep"][draw]
    if run < 0:
        off = -run - 1
    right = ~star & ~gem if cap < 1e5 else ~star
    fee = lambda x: max(x * CM, MF)  # noqa: E731
    groups = [dict(k=1, off=(off + i) % 4) for i in range(slots)] if o.get("stagger") else [dict(k=slots, off=off * every // 4)]
    for g in groups:
        g.update(cash=cap * g["k"] / slots, pos={}, sell=set(), buy=[], wk=set(W[g["off"]::every]), zone=np.array([], int), out=set())
    val = lambda p, j, px: p[0] * px[j] / p[3]  # noqa: E731
    eqs = lambda g, t: g["cash"] + sum(val(p, j, C[t]) for j, p in g["pos"].items())  # noqa: E731
    cv, nb, last = np.empty(n - s0), 0, s0

    def cands(g, t, zone):
        per = (eqs(g, t) if t >= s0 else g["cash"]) / g["k"]
        free = g["k"] - (len(g["pos"]) - len(g["sell"]))
        if free <= 0:
            return []
        held, out = {j for q in groups for j in q["pos"]}, []
        inds = {M["ind"][j] for j in held if j not in g["sell"]} if one_ind else None
        for j in zone:
            if j in held or j in g["out"] or not right[j] or not C[t, j] / F[t, j] * 100 * 1.012 + MF <= per:
                continue
            if one_ind and M["ind"][j] >= 0:
                if M["ind"][j] in inds:
                    continue
                inds.add(M["ind"][j])
            out.append(j)
            if len(out) == free:
                break
        return out
    for t in range(s0 - 1, n):
        if t >= s0:
            for g in groups:
                if g["sell"] or g["buy"]:
                    pe = eqs(g, t - 1)
                    for j in list(g["sell"]):
                        lo = .05 if stl is not None and stl[t, j] else lim[j]
                        if not np.isfinite(O[t, j]) or H[t, j] <= C[t - 1, j] * (1 - lo + .003):
                            continue
                        x = val(g["pos"].pop(j), j, O[t]) * (1 - SL)
                        g["cash"] += x - fee(x) - x * ST
                        g["sell"].discard(j)
                        if "log" in o:
                            o["log"].append(("卖", t, j))
                    for j in g["buy"]:
                        up = .05 if stl is not None and stl[t, j] else lim[j]
                        if len(g["pos"]) >= g["k"] or j in g["pos"] or not np.isfinite(O[t, j]) or O[t, j] >= C[t - 1, j] * (1 + up - .003):
                            continue
                        px, per = O[t, j] / F[t, j] * (1 + SL), min(pe / g["k"], g["cash"])
                        sh = int((per - max(per * CM, MF)) / px // 100 * 100)
                        if sh < 100:
                            continue
                        g["cash"] -= sh * px + fee(sh * px)
                        g["pos"][j] = [sh, O[t, j], t, F[t, j], O[t, j]]
                        nb += 1
                        if "log" in o:
                            o["log"].append(("买", t, j))
                    g["buy"] = []
            e = [eqs(g, t) for g in groups]
            cv[t - s0] = sum(e)
            if len(groups) > 1 and t - last >= 244:                                 # 分批的几份钱，一年拉平一次
                last, x = t, np.array(e) - sum(e) / len(e)
                give, need = np.array([min(max(v, 0), g["cash"]) for v, g in zip(x, groups)]), np.maximum(-x, 0)
                am = min(give.sum(), need.sum())
                if am > 1:
                    for g, a, b in zip(groups, give, need):
                        g["cash"] += am * (b / need.sum() - a / give.sum())
        if t + 1 >= n:
            break
        for g in groups:
            if t in g["wk"] or t == s0 - 1:
                r = L.get(t)
                if r is None:
                    continue
                if keep is not None:
                    r = r[keep[r]]
                a, held = pos_w.get(t), g["pos"]
                if ask and a is not None:
                    u = np.logical_and.reduce([m[a, r] for m in ask])
                    r = r[u | np.isin(r, list(held))] if held else r[u]
                if twice:
                    p = L.get(M["prev"].get(t, -1))
                    p = set() if p is None else set(p[keep[p]][:30] if keep is not None else p[:30])
                    r = np.array([j for j in r[:buf] if j in held or j in p], int)
                zone = np.array([], int) if bar[t] else r[:buf]
                z = set(zone.tolist())
                g["sell"] |= {j for j in held if j not in z}
                g["zone"], g["out"] = zone, set()
                g["buy"] = [] if weak is not None and weak[t] else cands(g, t, zone)
                continue
            if t < s0 or not (sl or tp or tr):
                continue
            hit = False
            for j, p in g["pos"].items():
                p[4] = max(p[4], C[t, j])
                if j in g["sell"]:
                    continue
                if (sl and C[t, j] / p[1] - 1 <= -sl) or (tp and C[t, j] / p[1] - 1 >= tp) or (tr and C[t, j] / p[4] - 1 <= -tr):
                    g["sell"].add(j)
                    g["out"].add(j)
                    hit = True
            if again and (hit or len(g["pos"]) < g["k"]) and len(g["zone"]) and not (weak is not None and weak[t]):
                g["buy"] = cands(g, t, g["zone"])
    return cv / cap, nb


def ready(kind, ask=True):
    """模拟要用的数据放进 ct.G，返回名单以外的条件。"""
    ideas.ready(kind)
    G, d = ct.G, ct.G["dates"]
    P = pd.read_pickle(OUT / f"prep_{kind}.pkl")
    assert (pd.DatetimeIndex(P["d"]) == d).all()
    P["ask"] |= {f"额≥{x}万": P["amt"] >= x * 1e4 for x in FLOOR}
    P["ask"]["行业强"] |= (P["ind"] < 0)[None]                                        # 没有分类的多为后来退市的，不能因此排除，否则等于提前知道它们会退市
    from screener import strategy
    import risk
    ok = strategy.market_state(risk.hs300(), 20)["ok"].reindex(d).ffill().fillna(False).values.astype(bool)
    rich = ideas.rich(d)
    m = len(G["star"])
    wk = [int(t) for t in P["wk"]]
    M = dict(ask=P["ask"], ind=P["ind"], st=P["st"], weak=~ok, row={t: i for i, t in enumerate(wk)}, prev=dict(zip(wk[1:], wk[:-1])),
             door={"两条": rich & ~ok, "只看贵": rich, "只看弱": ~ok, "不看": np.zeros(len(d), bool)}, keep=[np.random.default_rng(700 + i).random(m) < .7 for i in range(10)])
    return M, d


def singles():
    V = {"现在": {}}
    V |= {"去掉" + c: dict(list="去掉" + c) | (dict(st=True) if c == "ST" else {}) for c in POOL}
    V |= {k: dict(list=k) for k in ("只用线性", "只用树", "3年训练一次")} | {"去掉" + g: dict(list="去掉" + g) for g in GROUP}
    V |= {"去掉防火门": dict(door="不看"), "防火门只看贵": dict(door="只看贵"), "防火门只看弱": dict(door="只看弱"), "弱时只是不买新的": dict(door="不买新的")}
    V |= {f"跌出前 {b} 名才卖": dict(buf=b) for b in (3, 10, 20, 50, 100)} | {f"每 {e} 周看一次": dict(every=e) for e in (1, 2, 8, 12)}
    V |= {f"止损 {x:.0%}": dict(sl=x) for x in (.1, .15, .2, .3)} | {f"止损 {x:.0%} 马上换": dict(sl=x, again=True) for x in (.15, .2)}
    V |= {f"止盈 {x:.0%}": dict(tp=x) for x in (.15, .2, .3, .5)} | {f"止盈 {x:.0%} 马上换": dict(tp=x, again=True) for x in (.2, .3)}
    V |= {f"最高点回落 {x:.0%}": dict(trail=x) for x in (.15, .2)} | {"买前：" + a: dict(ask=(a,)) for a in ASK} | {"分 3 批换": dict(stagger=True)}
    assert len(V) == 60
    return V


def _job(x):
    o, i = x
    c, nb = account(o, i, _L[o["lists"][i // 4 % len(o["lists"])] if "lists" in o else o.get("list", "现在")], _M)
    return c.astype(np.float32), nb


def go(kind, V, runs, name, procs=4):
    global _L, _M
    t0 = time.time()
    _M, d = ready(kind)
    _L = {"现在": {t: np.asarray(v, int) for t, v in pd.read_pickle(DIR / kind / "ml_list.pkl").items()}}          # 正式的名单；重新训练的另外起名
    for f in ("lists.pkl", "lists_seed.pkl", "lists_amt_seed.pkl"):
        if (OUT / f).exists() and any("list" in o or "lists" in o for o in V.values()):
            _L |= {("重训1" if k == "现在" else k): v[kind] for k, v in pd.read_pickle(OUT / f).items()}
    if name == "single_a":                                                            # 不拿掉股票、什么都不改、拿 10 只，要和 ideas.sim 一分不差
        ct.G["ML"] = {t: (v if not _M["door"]["两条"][t] else v[:0]) for t, v in _L["现在"].items()}
        for s in range(2):
            a, b = ideas.sim({"ML": 10}, 50000, s, buf=30)[0] / 50000, account(dict(slots=10), -s - 1, _L["现在"], _M, cap=50000)[0]
            print(kind, "和原来的程序比，净值最大相差", f"{np.abs(a / b - 1).max():.1e}", flush=True)
    J = [(V[v], i) for v in V for i in range(runs)]
    with mp.get_context("fork").Pool(procs) as pool:
        R = pool.map(_job, J, chunksize=8)
    y = len(R[0][0]) / 244
    out = {v: (np.array([R[a * runs + i][0] for i in range(runs)]), float(np.mean([R[a * runs + i][1] for i in range(runs)])) / y) for a, v in enumerate(V)}
    pd.to_pickle(dict(d=d[ct.G["s0"]:], out=out), OUT / f"{name}_{kind}.pkl", protocol=4)
    print(kind, name, len(J), "次", f"{time.time() - t0:.0f}s", flush=True)


def grid_sets(top):
    V = {}
    asks = [a for r in range(4) for a in itertools.combinations(top, r)]
    for door, buf, every, sl, a in itertools.product(("两条", "不看", "只看弱", "不买新的"), (10, 20, 30, 50), (2, 4, 8), (None, .15, .2, .3), asks):
        V[(door, buf, every, sl, a)] = dict(door=door, buf=buf, every=every, sl=sl, ask=a)
    assert len(V) == 1536
    return V


def extra_sets():
    """补充（看过单项结果以后才加的，不在事先的方案里）：单项里及格的几条互相搭配。"""
    V = {"现在": {}}
    for tp, lu, ep, two in itertools.product((False, True), repeat=4):
        o, n = {}, []
        if tp:
            o |= dict(tp=.3, again=True); n.append("止盈30%马上换")
        ask = [k for k, u in (("没有涨停", lu), ("四季盈利", ep)) if u]
        if ask:
            o["ask"] = tuple(ask); n += ask
        if two:
            o["every"] = 2; n.append("每2周")
        if n:
            V["+".join(n)] = o
    return V


def final_sets():
    """两段年化都进前 10% 的组合（方案第 3 步），加上止盈幅度、买前条件天数的敏感度检查（补充）。"""
    V = {"现在": {}}
    g, G = pd.read_pickle(OUT / "grid_sum.pkl"), grid_sets(json.loads((OUT / "top.json").read_text()))
    for i in g["both"]:
        V[g["K"][i]] = G[g["K"][i]]
    for x in (.15, .2, .25, .3, .35, .4, .5, .7):
        V[f"止盈{x:.0%}马上换"] = dict(tp=x, again=True)
        V[f"止盈{x:.0%}马上换+没有涨停"] = dict(tp=x, again=True, ask=("没有涨停",))
    V["空位马上补（不止盈）"] = dict(tp=99, again=True)
    V["没有涨停"] = dict(ask=("没有涨停",))
    for e in (1, 2, 3, 4, 5, 6):
        V[f"每{e}周+止盈30%马上换"] = dict(tp=.3, again=True, every=e)
        V[f"每{e}周"] = dict(every=e)
    return V


NOW4, FREE3 = ("现在", "重训1", "重训2", "重训3"), ("去掉成交额", "去掉成交额·重训2", "去掉成交额·重训3")
PLUS = {"": {}, "+止盈": dict(tp=.3, again=True), "+没有涨停": dict(ask=("没有涨停",)), "+两条": dict(tp=.3, again=True, ask=("没有涨停",))}


def amount_sets():
    """补充（看过单项结果以后才加的）：去掉成交额门槛是不是真的。两边都用几次不同随机种子的训练；成交更贵时还在不在；门槛从 300 万到 5000 万；和止盈、没有涨停搭配。"""
    V = {}
    for v in NOW4 + FREE3:
        V |= {v + a: dict(list=v) | o for a, o in PLUS.items()} | {f"{v}｜滑点{x:.1%}": dict(list=v, slip=x) for x in (.002, .003, .005)}
    low = lambda o: o | dict(ask=("额≥1000万", *o.get("ask", ())))  # noqa: E731
    V |= {f"{v}｜额≥1000万{a}": dict(list=v) | low(o) for v in FREE3 for a, o in PLUS.items()}
    V |= {f"{v}｜额≥1000万+两条｜滑点{x:.1%}": dict(list=v, slip=x) | low(PLUS["+两条"]) for v in FREE3 for x in (.002, .003)}
    return V | {f"{v}｜额≥{x}万": dict(list=v, ask=(f"额≥{x}万",)) for v in FREE3 for x in FLOOR}


def again_sets():
    """补充：把单项里过关的几条（降低成交额门槛、止盈 30% 马上换、没有涨停）也放进排列组合，重排一次。名单每次运气轮流用不同随机种子的训练。"""
    V = {}
    for pool, door, buf, every, sl, tp, lu in itertools.product(("3000万", "1000万", "不设"), ("两条", "不看"), (10, 20, 30, 50), (2, 4, 8), (None, .2), (None, .3), (False, True)):
        ask = (("额≥1000万",) if pool == "1000万" else ()) + (("没有涨停",) if lu else ())
        V[(pool, door, buf, every, sl, tp, lu)] = dict(lists=NOW4[1:] if pool == "3000万" else FREE3, door=door, buf=buf, every=every, sl=sl, tp=tp, again=bool(tp), ask=ask)
    assert len(V) == 576
    return V


# ---------------------------------------------------------------- 汇总

def load(*names):
    """三段接起来：每种规则一个（次数 × 天）的净值表。"""
    d, C, N = None, {}, {}
    for name in names:
        if not (OUT / f"{name}_full.pkl").exists():
            continue
        R = {k: pd.read_pickle(OUT / f"{name}_{k}.pkl") for k in KIND}
        d = pd.DatetimeIndex(np.concatenate([R[k]["d"].values for k in KIND]))
        for v in R["pre"]["out"]:
            x = [R[k]["out"][v][0].astype(np.float64) for k in KIND]
            x[1] = x[1] * x[0][:, -1:]
            x[2] = x[2] * x[1][:, -1:]
            C[v] = np.concatenate(x, axis=1)
            N[v] = sum(w * R[k]["out"][v][1] for w, k in zip((3 / 19, 6 / 19, 10 / 19), KIND))
    return d, C, N


def seg(C, d, a, b):
    """每次运气在 a~b 年的年化、最大回撤。"""
    j = np.flatnonzero((d.year >= a) & (d.year <= b))
    X = np.c_[C[:, j[0] - 1] if j[0] else np.ones(len(C)), C[:, j]]
    y = (d[j[-1]] - d[j[0]]).days / 365.25
    return (X[:, -1] / X[:, 0]) ** (1 / y) - 1, (X / np.maximum.accumulate(X, axis=1) - 1).min(1)


def monthly(C, d):
    e = np.flatnonzero(np.r_[d.month[1:] != d.month[:-1], True])
    X = np.c_[np.ones(len(C)), C[:, e]]
    return (X[:, 1:] / X[:, :-1] - 1).mean(0), d[e]


def luck(M, base, n=4000, block=6, seed=3):
    """M：{规则: 每月平均收益}。每月比对照多赚多少的 t 值，以及"其实都没用"时最好的那种能碰巧到多少（月份整块重抽）。"""
    K = [v for v in M if v != base]
    X = np.array([M[v] - M[base] for v in K])
    T = X.shape[1]
    sd = np.maximum(X.std(1), 1e-9)                                                 # 重抽时也用原来的波动做分母：有些改法多数月份和对照一样，重抽后的波动会接近 0，t 值会虚高
    t = lambda Z: Z.mean(-1) / sd * T ** .5  # noqa: E731
    rng, Z, top = np.random.default_rng(seed), X - X.mean(1, keepdims=True), []
    for _ in range(n):
        st = rng.integers(0, T, T // block + 1)
        i = ((st[:, None] + np.arange(block)) % T).ravel()[:T]
        top.append(t(Z[:, i]).max())
    return dict(zip(K, t(X))), np.array(top)


HALF = ((2008, 2016), (2017, 2026))


def show():
    d, C, N = load("single_a", "single_b")
    _, C10, _ = load("single10_a", "single10_b")
    again = [v for v in C if v.startswith("重训")]
    V, med = singles(), np.median
    S, S10 = ({v: [seg(c[v], d, *h) for h in HALF] for v in c} for c in (C, C10))
    M = {v: monthly(c, d)[0] for v, c in C.items()}
    four = lambda s: [tuple(np.mean([s[v][h][q] for v in ["现在", *again]], axis=0) for q in (0, 1)) for h in (0, 1)]  # noqa: E731
    B = {"a": (S["现在"], S10["现在"]), "b": (four(S), four(S10))}                                     # 要重新训练的，和"多训练几次的平均"比
    M4 = np.mean([M[v] for v in ["现在", *again]], axis=0)
    b, b10 = B["a"]
    print("对照（现在的规则，3 只）", "  ".join(f"{h[0]}–{h[1]} {med(x[0]):+.1%}/{med(x[1]):.0%}" for h, x in zip(HALF, b)), f"一年买 {N['现在']:.0f} 次；拿 10 只", "  ".join(f"{med(x[0]):+.1%}/{med(x[1]):.0%}" for x in b10))
    for v in again:
        print(f"什么都不改、只是重新训练一次（{v}）：", "  ".join(f"{med(x[0]):+.1%}/{med(x[1]):.0%}" for x in S[v]), "；拿 10 只", "  ".join(f"{med(x[0]):+.1%}/{med(x[1]):.0%}" for x in S10[v]))
    names = [v for v in C if v != "现在" and v not in again]
    Z = {"对照": np.zeros_like(M4)} | {v: M[v] - (M4 if "list" in V[v] else M["现在"]) for v in names}
    t, top = luck(Z, "对照")
    rows = []
    safe = lambda q: all(a >= -.005 and c >= -.02 for a, c in q)  # noqa: E731
    for v in names:
        y3, y10 = B["b" if "list" in V[v] else "a"]
        D = [(med(x[0] - y[0]), med(x[1] - y[1])) for x, y in zip(S[v], y3)]                          # 同一次运气两两相减
        D10 = [(med(x[0] - y[0]), med(x[1] - y[1])) for x, y in zip(S10[v], y10)]
        good = safe(D) and any(a >= .01 or c >= .03 for a, c in D)
        rows.append(dict(name=v, a1=D[0][0], d1=D[0][1], a2=D[1][0], d2=D[1][1], t=float(t[v]), luck=float((top >= t[v]).mean()), good=bool(good), good10=bool(good and safe(D10)), n=N[v],
                         a10=[x[0] for x in D10], d10=[x[1] for x in D10], win=[float((x[0] > y[0]).mean()) for x, y in zip(S[v], y3)]))
    print(f"{len(rows)} 种其实都没用时，最好的那种 t 值也会有 {med(top):.1f}（95% 的情况不超过 {np.quantile(top, .95):.1f}）\n改法 | 2008–2016 年化差 / 回撤差 | 2017–2026 | t 值（碰巧的可能）| 一年买几次 | 拿 10 只时两段的年化差、回撤差 | 及格")
    for r in rows:
        print(f"{r['name']:<16} | {r['a1']:+.1%} / {r['d1']:+.0%} | {r['a2']:+.1%} / {r['d2']:+.0%} | {r['t']:+.1f}（{r['luck']:.0%}）| {r['n']:.0f} | " + " ".join(f"{a:+.1%}/{c:+.0%}" for a, c in zip(r["a10"], r["d10"])) + f" | {'✓ 10 只也行' if r['good10'] else '✓ 但 10 只不行' if r['good'] else ''}")
    asks = sorted((r for r in rows if r["name"].startswith("买前：")), key=lambda r: -r["a1"])[:3]
    (OUT / "top.json").write_text(json.dumps([r["name"][3:] for r in asks], ensure_ascii=False))
    print("买前条件里 2008–2016 年最好的 3 条（放进排列组合）：", [(r["name"][3:], f"{r['a1']:+.1%}") for r in asks])
    pd.to_pickle(dict(rows=rows, base=[(float(med(x[0])), float(med(x[1]))) for x in b], top=top, n0=N["现在"]), OUT / "single_sum.pkl")


def show2():
    d, C, N = load("grid")
    K = list(C)
    Q = np.array([[np.median(z) for h in HALF for z in seg(C[v], d, *h)] for v in K])                 # 前段年化、回撤，后段年化、回撤
    M = {v: monthly(C[v], d)[0] for v in K}
    yr = monthly(C[K[0]], d)[1].year
    sh = np.array([[(lambda m: (m.mean() - .015 / 12) / m.std() * 12 ** .5)(M[v][(yr >= h[0]) & (yr <= h[1])]) for h in HALF] for v in K])
    now = K.index(("两条", 30, 4, None, ()))
    nm = lambda v: f"防火门{v[0]}、跌出前{v[1]}卖、每{v[2]}周、" + ("不止损" if not v[3] else f"止损{v[3]:.0%}") + ("、买前：" + "+".join(v[4]) if v[4] else "")  # noqa: E731
    rk = lambda x: pd.Series(x).rank(ascending=False).values  # noqa: E731
    print(f"{len(K)} 种组合，现在的规则：2008–2016 {Q[now, 0]:+.1%}/{Q[now, 1]:.0%} 排第 {rk(Q[:, 0])[now]:.0f}；2017–2026 {Q[now, 2]:+.1%}/{Q[now, 3]:.0%} 排第 {rk(Q[:, 2])[now]:.0f}")
    out = dict(K=K, Q=Q, sh=sh, now=now, N=[N[v] for v in K])
    for lab, x, y in (("年化", Q[:, 0], Q[:, 2]), ("夏普", sh[:, 0], sh[:, 1]), ("回撤", Q[:, 1], Q[:, 3])):
        print(f"前后两段的名次相关（{lab}）：{pd.Series(x).rank().corr(pd.Series(y).rank()):+.2f}")
    for lab, i, j in (("用 2008–2016 年挑", 0, 2), ("用 2017–2026 年挑", 2, 0)):
        b = int(Q[:, i].argmax())
        tb = np.argsort(-Q[:, i])[:15]
        print(f"{lab}年化最高的：{nm(K[b])}\n   挑的那段 {Q[b, i]:+.1%}/{Q[b, i + 1]:.0%}，放到另一段 {Q[b, j]:+.1%}/{Q[b, j + 1]:.0%}，排第 {rk(Q[:, j])[b]:.0f} / {len(K)}；另一段现在的规则 {Q[now, j]:+.1%}/{Q[now, j + 1]:.0%}；挑出的前 15 名在另一段平均 {Q[tb, j].mean():+.1%}，全部组合平均 {Q[:, j].mean():+.1%}")
    for a, f in (("防火门", 0), ("卖出名次", 1), ("多久看一次", 2), ("止损", 3)):
        g = pd.DataFrame(Q[:, [0, 1, 2, 3]], columns=["年化1", "回撤1", "年化2", "回撤2"]).groupby([str(v[f]) for v in K]).mean()
        print(a, {k: f"{r.年化1:+.1%}/{r.回撤1:.0%} → {r.年化2:+.1%}/{r.回撤2:.0%}" for k, r in g.iterrows()})
    for a in dict.fromkeys(x for v in K for x in v[4]):
        u = np.array([a in v[4] for v in K])
        print(f"买前：{a} 加 − 不加：", "  ".join(f"{Q[u, c].mean() - Q[~u, c].mean():+.1%}" for c in range(4)))
    k10 = len(K) // 10
    both = [i for i in range(len(K)) if rk(Q[:, 0])[i] <= k10 and rk(Q[:, 2])[i] <= k10]
    print(f"两段年化都进前 10% 的有 {len(both)} 种（名次毫无关系时会有 {len(K) * .01:.0f} 种左右）：")
    for i in sorted(both, key=lambda i: -(Q[i, 0] + Q[i, 2]))[:12]:
        print(f"   {nm(K[i])}：{Q[i, 0]:+.1%}/{Q[i, 1]:.0%} → {Q[i, 2]:+.1%}/{Q[i, 3]:.0%}，一年买 {N[K[i]]:.0f} 次")
    t, top = luck(M, K[now], n=1000)
    b = max(t, key=t.get)
    print(f"比现在的规则多赚最有把握的：{nm(b)}，t {t[b]:.1f}；都没用时最好的那种 t 值中位 {np.median(top):.1f}，95% 分位 {np.quantile(top, .95):.1f}，碰巧的可能 {(top >= t[b]).mean():.0%}")
    pd.to_pickle(out | dict(both=both, t=t, top=top), OUT / "grid_sum.pkl")


def show3():
    """补充的搭配：3 只 40 次、10 只 12 次，和现在的规则两两相减。"""
    for name, lab in (("extra", "拿 3 只"), ("extra10", "拿 10 只")):
        d, C, N = load(name)
        S = {v: [seg(c, d, *h) for h in HALF] for v, c in C.items()}
        t, top = luck({v: monthly(c, d)[0] for v, c in C.items()}, "现在")
        b, med = S["现在"], np.median
        print(lab, "现在的规则", "  ".join(f"{med(x[0]):+.1%}/{med(x[1]):.0%}" for x in b), f"一年买 {N['现在']:.0f} 次；都没用时最好的 t 值中位 {med(top):.1f}，95% 不超过 {np.quantile(top, .95):.1f}")
        for v in sorted(t, key=lambda v: -t[v]):
            print(f"   {v:<24}", "  ".join(f"{med(x[0]):+.1%}/{med(x[1]):.0%}（差 {med(x[0] - y[0]):+.1%}/{med(x[1] - y[1]):+.0%}）" for x, y in zip(S[v], b)), f"t {t[v]:+.1f}（碰巧 {(top >= t[v]).mean():.0%}） 一年买 {N[v]:.0f} 次")


def show4():
    """复核：每种 40 次，拿 3 只和拿 10 只。碰巧的可能按"测过的所有规则里最好的那种"算。"""
    nm = lambda v: v if isinstance(v, str) else f"{v[0]}/前{v[1]}/每{v[2]}周/" + ("不止损" if not v[3] else f"止损{v[3]:.0%}") + ("/" + "+".join(v[4]) if v[4] else "")  # noqa: E731
    med, out = np.median, {}
    for n, fam in ((3, ("single_a", "extra", "final")), (10, ("single10_a", "extra10", "final10"))):
        d, C, N = load(*fam)                                                                           # 同名的用后面那份（40 次）
        B = C["现在"]
        Z = {"对照": np.zeros(len(monthly(B, d)[0]))} | {v: monthly(c, d)[0] - monthly(B[:len(c)], d)[0] for v, c in C.items() if v != "现在"}      # 次数少的，只和同一批运气的对照比
        t, top = luck(Z, "对照", n=2000)
        S = {v: [seg(c, d, *h) for h in HALF] for v, c in C.items()}
        b = S["现在"]
        pair = lambda x, y: (float(med(x[0] - y[0][:len(x[0])])), float(med(x[1] - y[1][:len(x[1])])))  # noqa: E731
        out[n] = {v: dict(q=[(float(med(x[0])), float(med(x[1]))) for x in S[v]], dif=[pair(x, y) for x, y in zip(S[v], b)], t=float(t.get(v, 0)), p=float((top >= t.get(v, -9)).mean()), n=N[v], win=[float((x[0] > y[0][:len(x[0])]).mean()) for x, y in zip(S[v], b)]) for v in C}
        print(f"拿 {n} 只：一共 {len(t)} 种都没用时，最好的那种 t 值中位 {med(top):.1f}，95% 不超过 {np.quantile(top, .95):.1f}")
    pd.to_pickle(out, OUT / "final_sum.pkl")
    line = lambda v: " ‖ ".join(f"{n} 只 " + "  ".join(f"{q[0]:+.1%}/{q[1]:.0%}（{z[0]:+.1%}/{z[1]:+.0%}）" for q, z in zip(out[n][v]["q"], out[n][v]["dif"])) + f" t {out[n][v]['t']:+.1f}（碰巧 {out[n][v]['p']:.0%}）买 {out[n][v]['n']:.0f}" for n in (3, 10))  # noqa: E731
    print("现在的规则", line("现在"))
    g = [v for v in out[3] if not isinstance(v, str) and v in out[10]]
    safe = lambda v: all(a >= -.005 and c >= -.02 for n in (3, 10) for a, c in out[n][v]["dif"])  # noqa: E731
    print(f"\n71 种组合复核：两段、3 只和 10 只都不变差的有 {sum(map(safe, g))} 种")
    for v in sorted(filter(safe, g), key=lambda v: -(out[3][v]["t"] + out[10][v]["t"]))[:12]:
        print("  ", nm(v), line(v))
    print("\n止盈幅度、多久看一次（敏感度）：")
    for v in out[3]:
        if isinstance(v, str) and v in out[10] and ("马上换" in v or v.startswith("每") or "空位" in v):
            print("  ", v, line(v))


def show5():
    """成交额门槛的复核：去掉门槛的 3 次训练平均，和现在规则的 4 次训练平均，同一批运气两两相减。"""
    med, out = np.median, {}
    for n, fam in ((3, ("single_a", "single_b", "extra", "final")), (10, ("single10_a", "single10_b", "extra10", "final10"))):
        d, C, _ = load(*fam)
        Z = {"对照": np.zeros(len(monthly(C["现在"], d)[0]))} | {v: monthly(c, d)[0] - monthly(C["现在"][:len(c)], d)[0] for v, c in C.items() if v != "现在"}
        d, C, N = load("amount" if n == 3 else "amount10")
        S = {v: [seg(c, d, *h) for h in HALF] for v, c in C.items()}
        M = {v: monthly(c, d)[0] for v, c in C.items()}
        ym = monthly(C["现在"], d)[1]
        avg = lambda vs: [tuple(np.mean([S[v][h][q] for v in vs], axis=0) for q in (0, 1)) for h in (0, 1)]  # noqa: E731
        mon = lambda vs: np.mean([M[v] for v in vs], axis=0)  # noqa: E731
        rows = {}
        for lab, vs, ref in [(f"现在的规则{a}", [v + a for v in NOW4], "") for a in PLUS] + [(f"去掉门槛{a}", [v + a for v in FREE3], "") for a in PLUS] \
                + [(f"去掉门槛，滑点 {x}", [f"{v}｜滑点{x}" for v in FREE3], r) for x in ("0.2%", "0.3%", "0.5%") for r in (f"｜滑点{x}", "")] + [(f"门槛 {x} 万", [f"{v}｜额≥{x}万" for v in FREE3], "") for x in FLOOR] + [(f"门槛 1000 万{a}", [f"{v}｜额≥1000万{a}" for v in FREE3], "") for a in list(PLUS)[1:]] \
                + [(f"门槛 1000 万+两条，滑点 {x}", [f"{v}｜额≥1000万+两条｜滑点{x}" for v in FREE3], r) for x in ("0.2%", "0.3%") for r in (f"｜滑点{x}", "")] + [("单看训练 " + v, [v], "") for v in FREE3]:
            b = [v + ref for v in NOW4]
            A, B, z = avg(vs), avg(b), mon(vs) - mon(b)
            t = lambda q: q.mean() / max(q.std(), 1e-9) * len(q) ** .5  # noqa: E731
            yd = pd.Series(z).groupby(ym.year).sum()
            rows[lab + ("（对照也按同样滑点）" if ref else "")] = dict(q=[(med(x[0]), med(x[1])) for x in A], dif=[(med(x[0] - y[0]), med(x[1] - y[1])) for x, y in zip(A, B)], t=t(z), t3=[t(z[(ym.year >= a) & (ym.year <= c)]) for a, c in ((2008, 2010), (2011, 2016), (2017, 2026))],
                                                                         yrs=int((yd > 0).sum()), drop=min(t(z[ym.year != y]) for y in range(2008, 2027)), n=np.mean([N[v] for v in vs]), win=[(x[0] > y[0]).mean() for x, y in zip(A, B)], z=z)
        _, top = luck(Z | {k: r["z"] for k, r in rows.items()}, "对照", n=1500)
        print(f"\n拿 {n} 只：连这次一共比过 {len(Z) + len(rows) - 1} 种，都没用时最好的那种 t 值中位 {med(top):.1f}，95% 不超过 {np.quantile(top, .95):.1f}")
        for k, r in rows.items():
            r["p"] = float((top >= r["t"]).mean())
            print(f"   {k:<30}" + "  ".join(f"{a:+.1%}/{b:.0%}（{x:+.1%}/{y:+.0%}）" for (a, b), (x, y) in zip(r["q"], r["dif"])) + f" t {r['t']:+.1f}（碰巧 {r['p']:.0%}）三段 t " + "、".join(f"{x:+.1f}" for x in r["t3"]) + f"；19 年里 {r['yrs']} 年更好，去掉最好一年 t {r['drop']:.1f}；40 次里更好的 {r['win'][0]:.0%}、{r['win'][1]:.0%}；一年买 {r['n']:.0f}")
        out[n] = rows
    pd.to_pickle(out, OUT / "amount_sum.pkl")


def verdict(r):
    a, c = (r["a1"], r["a2"]), (r["d1"], r["d2"])
    if r["good10"]:
        return "两段都不变差，拿 10 只也一样"
    if max(map(abs, a)) < .01 and max(map(abs, c)) < .03:
        return "没有差别"
    if max(a) < .005 and min(a) < -.01:
        return "更差" if r["t"] <= -1 or max(r["a10"]) < -.005 else "没有可靠的差别"
    if max(a) >= .01 and min(a) < -.005:
        return "一段好，一段差"
    if min(c) < -.03:
        return "回撤更深"
    return "没有可靠的差别"


def show6():
    """把过关的几条也放进去重排的 576 种。"""
    d, C, N = load("again")
    K = list(C)
    Q = np.array([[np.median(z) for h in HALF for z in seg(C[v], d, *h)] for v in K])
    M = {v: monthly(C[v], d)[0] for v in K}
    base, best = ("3000万", "两条", 30, 4, None, None, False), ("1000万", "两条", 30, 4, None, .3, True)
    nm = lambda v: f"门槛{v[0]}/防火门{v[1]}/前{v[2]}/每{v[3]}周/" + ("不止损" if not v[4] else f"止损{v[4]:.0%}") + ("/止盈30%马上换" if v[5] else "") + ("/没有涨停" if v[6] else "")  # noqa: E731
    rk = np.stack([pd.Series(Q[:, c]).rank(ascending=False).values for c in (0, 2)], 1)
    t, top = luck(M, base, n=1500)
    f = lambda i: f"{Q[i, 0]:+.1%}/{Q[i, 1]:.0%}（第 {rk[i, 0]:.0f}） → {Q[i, 2]:+.1%}/{Q[i, 3]:.0%}（第 {rk[i, 1]:.0f}），一年买 {N[K[i]]:.0f} 次" + (f"，t {t[K[i]]:.1f}" if K[i] in t else "")  # noqa: E731
    print(f"{len(K)} 种；现在的规则 {f(K.index(base))}\n只加过关的三条 {f(K.index(best))}\n名次相关 年化 {pd.Series(rk[:, 0]).corr(pd.Series(rk[:, 1])):+.2f}")
    for lab, a in (("用 2008–2016 年挑", 0), ("用 2017–2026 年挑", 2)):
        print(f"{lab}：", nm(K[int(Q[:, a].argmax())]), f(int(Q[:, a].argmax())))
    for a, lab in enumerate(("成交额门槛", "防火门", "卖出名次", "多久看一次", "止损", "止盈", "没有涨停")):
        g = pd.DataFrame(Q, columns=list("abcd")).groupby([str(v[a]) for v in K]).mean()
        print(lab, {k: f"{r.a:+.1%}/{r.b:.0%} → {r.c:+.1%}/{r.d:.0%}" for k, r in g.iterrows()})
    k10 = len(K) // 10
    both = [i for i in range(len(K)) if (rk[i] <= k10).all()]
    print(f"两段都进前 10% 的 {len(both)} 种，其中", {lab: {k: n for k, n in pd.Series([str(K[i][a]) for i in both]).value_counts().items()} for a, lab in enumerate(("门槛", "防火门", "名次", "周", "止损", "止盈", "没有涨停"))})
    for i in sorted(both, key=lambda i: rk[i].sum())[:10]:
        print("  ", nm(K[i]), f(i))
    b = max(t, key=t.get)
    print(f"t 最高的 {nm(b)} {t[b]:.1f}；只加三条 t {t[best]:.1f}，碰巧 {(top >= t[best]).mean():.0%}；都没用时最好的中位 {np.median(top):.1f}，95% 不超过 {np.quantile(top, .95):.1f}")
    pd.to_pickle(dict(K=K, Q=Q, rk=rk, t=t, top=top, N=N), OUT / "again_sum.pkl")


def three(kind):
    """同一口径的参照："今天"页现在跟的三策略组合，5 万元全买股票，24 种先后顺序。"""
    ideas.ready(kind)
    G = ct.G
    pd.to_pickle(np.array([ideas.sim({"JS": 3, "DL": 3, "AN": 2}, 50000, i, buf=30)[0] / 50000 for i in range(24)]), OUT / f"three_{kind}.pkl")
    print(kind, "三策略", len(G["dates"]) - G["s0"], "天")


def whole():
    """整个组合：总本金 5 万，机器 3 只占 2/3，标普500、黄金各 1/6，每年第一个交易日恢复比例（换手扣 0.1%）。现在的规则是 4 次训练、改完是 3 次训练，各 40 次运气。"""
    import ideas_assets
    d, C, _ = load("amount")
    A, new, w = ideas_assets.daily(d)[["标普500", "黄金"]].values, np.r_[False, d.year[1:] != d.year[:-1]], np.array([2 / 3, 1 / 6, 1 / 6])

    def blend(C):
        r = np.diff(np.c_[np.ones(len(C)), C], axis=1) / np.c_[np.ones(len(C)), C[:, :-1]]
        v, o = np.tile(w, (len(C), 1)), np.empty_like(C)
        for t in range(C.shape[1]):
            if new[t]:
                s = v.sum(1, keepdims=True)
                v = w * (s - np.abs(v - w * s).sum(1, keepdims=True) * .001)
            v = v * np.c_[1 + r[:, t], np.full(len(C), 1 + A[t, 0]), np.full(len(C), 1 + A[t, 1])]
            o[:, t] = v.sum(1)
        return o
    T = [pd.read_pickle(OUT / f"three_{k}.pkl") for k in KIND]
    T[1] = T[1] * T[0][:, -1:]
    T[2] = T[2] * T[1][:, -1:]
    R = {"现在的规则": [v for v in NOW4], "只改后两条": [v + "+两条" for v in NOW4], "只改第一条": [v + "｜额≥1000万" for v in FREE3], "三条都改": [v + "｜额≥1000万+两条" for v in FREE3],
         "成交贵一倍": [v + "｜额≥1000万+两条｜滑点0.2%" for v in FREE3], "成交贵两倍": [v + "｜额≥1000万+两条｜滑点0.3%" for v in FREE3]}
    R = {k: np.concatenate([blend(C[v]) for v in vs]) for k, vs in R.items()} | {"三策略组合": np.concatenate(T, axis=1)}
    med, rows, Y = np.median, [], {}
    for k, X in R.items():
        z = [seg(X, d, *h) for h in ((2008, 2026), *HALF)]
        e = pd.DataFrame(X.T, index=d).resample("ME").last()
        Y[k] = [float(med(X[:, np.flatnonzero(d.year == y)[-1]] / (X[:, np.flatnonzero(d.year == y)[0] - 1] if y > 2008 else 1.0) - 1)) for y in range(2008, 2027)]
        rows.append(dict(name=k, all=float(med(z[0][0])), dd=float(med(z[0][1])), a1=float(med(z[1][0])), d1=float(med(z[1][1])), a2=float(med(z[2][0])), d2=float(med(z[2][1])), y=Y[k][-1], lo=float(np.quantile(z[0][0], .1)), hi=float(np.quantile(z[0][0], .9)),
                         lose3=float(((e.shift(-36) / e - 1).dropna() < 0).mean().median()), ten=float(5 * med((1 + z[2][0]) ** 10))))
        r = rows[-1]
        print(f"| {k} | {r['all']:+.1%}（{r['lo']:+.0%}~{r['hi']:+.0%}） | {r['dd']:.0%} | {r['a1']:+.1%} / {r['d1']:.0%} | {r['a2']:+.1%} / {r['d2']:.0%} | {r['y']:+.1%} | {r['lose3']:.0%} | {r['ten']:.1f} 万 |")
    Y = pd.DataFrame(Y, index=range(2008, 2027))
    print((Y * 100).round(1).to_string(), "\n三条都改比现在好的年数", int((Y["三条都改"] > Y["现在的规则"]).sum()), "/ 19")
    pd.to_pickle(dict(rows=rows, year=Y), OUT / "whole_sum.pkl")


LABEL = {"去掉ST": "允许买 ST", "去掉成交额": "不看成交额", "去掉流通市值": "不看流通市值", "去掉连续亏损": "允许连亏 4 季", "去掉解禁": "允许快解禁的", "只用线性": "只用线性模型", "只用树": "只用树模型", "3年训练一次": "3 年才重新训练一次"} \
    | {"去掉" + g: f"打分时不看{g}" for g in GROUP}


def write():
    """结果写成 reports/machine_rules.json（网页测试区用），并打印报告里的表。"""
    Z, g, h = pd.read_pickle(OUT / "single_sum.pkl"), pd.read_pickle(OUT / "final_sum.pkl"), pd.read_pickle(OUT / "amount_sum.pkl")
    sure = {"止盈 30% 马上换": g[10]["止盈30%马上换"]["p"], "去掉成交额": h[10]["去掉门槛"]["p"]}
    V, rows = singles(), []
    for r in Z["rows"]:
        kind = "删 / 改" if not any(k in V[r["name"]] for k in ("sl", "tp", "trail", "ask", "stagger")) else "加"
        say = f"过关：两段都更好；拿 10 只时碰巧的可能 {max(sure[r['name']], .01):.0%}" if r["name"] in sure else verdict(r)
        rows.append({k: round(r[k], 6) for k in ("a1", "d1", "a2", "d2")} | dict(name=LABEL.get(r["name"], r["name"]), kind=kind, say=say, t=round(r["t"], 1), a10=[round(x, 6) for x in r["a10"]], d10=[round(x, 6) for x in r["d10"]]))
    key = ["去掉成交额", "止盈 30% 马上换", "买前：没有涨停", "去掉防火门", "每 8 周看一次", "止损 15%", "止损 20%", "买前：没有跌停", "买前：20日线上", "只用线性"]
    by, q = {r["name"]: r for r in rows}, pd.read_pickle(OUT / "grid_sum.pkl")
    b, w = Z["base"], pd.read_pickle(OUT / "again_sum.pkl")
    i = w["K"].index(("1000万", "两条", 30, 4, None, .3, True))
    out = dict(date="2027-01-02", intro=f"现在的规则（拿 3 只）是 2008–2016 年 {b[0][0]:+.1%}、回撤 {b[0][1]:.0%}，2017–2026 年 {b[1][0]:+.1%}、回撤 {b[1][1]:.0%}。下面是改一条之后差多少：正数是更好（回撤差为正是跌得更浅）。试了 {len(rows)} 种，真正过关的只有 {len(sure)} 条，都还没有改进规则里。“不看成交额”是去掉“近 20 天日均成交 3000 万以上”这条要求。",
               grid=f"又把防火门、卖出名次、多久看一次、止损、买前条件排列成 {len(q['K'])} 种组合：没有一种比现在的规则可靠地更好，最好的那种碰巧的可能有 {(q['top'] >= max(q['t'].values())).mean():.0%}。再把过关的几条也放进去重排 {len(w['K'])} 种：其他都不动、只加下面那三条的，两段分别排第 {w['rk'][i, 0]:.0f} 和第 {w['rk'][i, 1]:.0f}，是两段都排进前 10% 的 {int((w['rk'] <= len(w['K']) // 10).all(1).sum())} 种之一。",
               top=[by[LABEL.get(k, k)] for k in key], rows=rows, whole=[{k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in pd.read_pickle(OUT / "whole_sum.pkl")["rows"]])
    (ideas.bm.ROOT / "reports" / "machine_rules.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    f = lambda x: f"{x * 100:+.1f}"  # noqa: E731
    for kind in ("删 / 改", "加"):
        print(f"\n**{kind}**\n\n| 改法 | 2008–2016 年化 / 回撤 | 2017–2026 年化 / 回撤 | 拿 10 只：前段、后段年化 | t 值 | 结论 |\n| --- | --- | --- | --- | --- | --- |")
        for r in rows:
            if r["kind"] == kind:
                print(f"| {r['name']} | {f(r['a1'])} / {f(r['d1'])} | {f(r['a2'])} / {f(r['d2'])} | {f(r['a10'][0])}、{f(r['a10'][1])} | {r['t']:+.1f} | {r['say']} |")


if __name__ == "__main__":
    cmd, arg = sys.argv[1], sys.argv[2:]
    if cmd == "prep":
        prep(arg[0])
    elif cmd == "lists":
        lists()
    elif cmd == "seeds":
        seeds()
    elif cmd == "single":
        V = {k: v for k, v in singles().items() if ("list" in v) == (arg[1] == "b")}
        V |= {f"重训{i}": dict(list=f"重训{i}") for i in (1, 2, 3)} if arg[1] == "b" else {}
        go(arg[0], V, 40, "single_" + arg[1])
        go(arg[0], {k: v | dict(slots=10) for k, v in V.items()}, 12, "single10_" + arg[1])
    elif cmd == "grid":
        go(arg[0], grid_sets(json.loads((OUT / "top.json").read_text())), 12, "grid")
    elif cmd == "extra":
        go(arg[0], extra_sets(), 40, "extra")
        go(arg[0], {k: v | dict(slots=10) for k, v in extra_sets().items()}, 12, "extra10")
    elif cmd == "final":
        go(arg[0], final_sets(), 40, "final")
        go(arg[0], {k: v | dict(slots=10) for k, v in final_sets().items()}, 40, "final10")
    elif cmd == "seeds_amt":
        seeds_amt()
    elif cmd == "amount":
        go(arg[0], amount_sets(), 40, "amount")
        go(arg[0], {k: v | dict(slots=10) for k, v in amount_sets().items()}, 40, "amount10")
    elif cmd == "again":
        go(arg[0], again_sets(), 12, "again")
    elif cmd == "show":
        show()
    elif cmd == "show2":
        show2()
    elif cmd == "show3":
        show3()
    elif cmd == "show4":
        show4()
    elif cmd == "show5":
        show5()
    elif cmd == "show6":
        show6()
    elif cmd == "three":
        three(arg[0])
    elif cmd == "whole":
        whole()
    elif cmd == "write":
        write()
