"""跳出现有条件的 10 个新方向。方案和及格标准写在 reports/ideas_20261224.md 第一节（先于结果提交），这里只负责算。

    python scripts/ideas.py panel full|old|pre        # 每段的特征、当时的总市值、股息率、各种排名（先跑过 oos_test.py prep、capital_tiers.py prep）
    python scripts/ideas.py learn                     # 丙：机器逐年滚动学习，三段一起
    python scripts/ideas.py pick full|old|pre         # 丙、丁、戊、己：5 万元账户，和同样拿 10 只的简单做法比
    python scripts/ideas.py nomkt full|old|pre        # 乙要用：A 去掉"大盘弱就不开新仓"以后的名单
    python scripts/ideas.py timing full|old|pre       # 乙（贵的时候才看均线）、辛（换成交方式）
    python scripts/ideas.py round2 full|old|pre       # 第二轮：机器的 9 种用法、4 种搭配
    python scripts/ideas.py luck full|old|pre         # 运气检验：同一个股票池里随便挑 200 次
    python scripts/ideas.py show                      # 第二轮汇总：只按 2008–2016 年挑，再看 2017 年以后
    python scripts/ideas.py round3 full|old|pre       # 第三轮：多久看一次、要不要和简单做法的打分合起来；show3 汇总
    python scripts/ideas.py verdict                   # 第一轮按写好的标准判定
    python scripts/ideas.py model                     # 用全部样本训练一份，存到 data/models/
    python scripts/ideas.py half full|old|pre         # 一半钱买股票时的股票部分，给 ideas_assets.py final 用
口径和 scripts/risk.py 一样：5 万元、只买主板、100 股取整、最低 5 元佣金、含退市股、4 个起始周取中位数。
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd

import backtest_main as bm
import capital_tiers as ct
import oos_test
from oos_fetch import DIR
from screener import fundpanel, store

CAP, KIND = 50000, ("pre", "old", "full")
NAME = {"SP": "简单做法 10 只", "ML": "丙 机器每年自己学", "D1": "丁1 最小市值", "D2": "丁2 小市值+冷门", "E1": "戊 业绩变好+冷门", "F1": "己1 高股息", "F2": "己2 高股息+低波动"}
X = {}


# ---------------------------------------------------------------- 通用数据

def _roll(x, k, f, q=.6):
    r = x.rolling(k, min_periods=max(3, int(k * q)))
    return getattr(r, f)()


FEAT = {
    **{f"涨幅{k}": (lambda k=k: X["F"] / X["F"].shift(k) - 1) for k in (5, 20, 60, 120, 250)},
    **{f"波动{k}": (lambda k=k: _roll(X["r"], k, "std")) for k in (20, 60, 120)},
    "最大单日涨20": lambda: _roll(X["r"], 20, "max"), "最大单日跌20": lambda: _roll(X["r"], 20, "min"), "偏度60": lambda: _roll(X["r"], 60, "skew"),
    **{f"换手{k}": (lambda k=k: _roll(X["turn"], k, "mean")) for k in (5, 20, 60, 120)},
    "换手5比60": lambda: _roll(X["turn"], 5, "mean") / _roll(X["turn"], 60, "mean"), "换手20比120": lambda: _roll(X["turn"], 20, "mean") / _roll(X["turn"], 120, "mean"),
    "振幅20": lambda: _roll(X["h"] / X["l"] - 1, 20, "mean"),
    **{f"离均线{k}": (lambda k=k: X["F"] / _roll(X["F"], k, "mean") - 1) for k in (20, 60, 250)},
    "离年高点": lambda: X["F"] / _roll(X["F"], 250, "max") - 1, "离年低点": lambda: X["F"] / _roll(X["F"], 250, "min") - 1,
    "隔夜20": lambda: _roll(X["o"] / X["pc"] - 1, 20, "sum"), "日内20": lambda: _roll(X["c"] / X["o"] - 1, 20, "sum"),
    "量价相关20": lambda: _pv(20), "冲击成本20": lambda: _roll(X["r"].abs() / X["amt"].where(X["amt"] > 0), 20, "mean"),
    "涨停次数20": lambda: _roll((X["r"] > .095).astype("float32").where(X["r"].notna()), 20, "sum"), "跌停次数20": lambda: _roll((X["r"] < -.095).astype("float32").where(X["r"].notna()), 20, "sum"),
    "波动收缩": lambda: _roll(X["r"], 20, "std") / _roll(X["r"], 120, "std"),
    "流通市值": lambda: X["fmv"], "总市值": lambda: X["tmv"], "股价": lambda: X["raw"],
    "净资产比市值": lambda: X["bp"], "盈利比市值": lambda: X["ep"], "营收比市值": lambda: X["rev"] / X["tmv0"], "净资产回报": lambda: X["ep"] / X["bp"].where(X["bp"] > 0),
    "扣非改善": lambda: X["yoy"] / X["tmv0"], "扣非改善加速": lambda: X["yoy2"] / X["tmv0"], "营收增速": lambda: X["revg"],
}                                                                                # 不放行业：后来退市的股票都没有行业分类，机器会从这里认出它们（第一次跑时查出，已去掉重跑）


def _pv(k):
    a, b = X["r"], np.log(X["turn"].where(X["turn"] > 0))
    b = b.where(a.notna())
    a = a.where(b.notna())
    m = lambda x: _roll(x, k, "mean")  # noqa: E731
    ma, mb = m(a), m(b)
    return (m(a * b) - ma * mb) / np.sqrt((m(a * a) - ma ** 2) * (m(b * b) - mb ** 2))


def _rank(k):
    """一个特征在每个周末、股票池里的排名，换成 −0.5 ~ 0.5；没有数据的记 0。"""
    v = FEAT[k]()
    v = np.asarray(v, dtype=np.float32)[X["wk"]] if not isinstance(v, pd.DataFrame) else v.values[X["wk"]].astype(np.float32)
    v = np.where(X["U"].values[X["wk"]] & np.isfinite(v), v, np.nan)
    return np.nan_to_num(pd.DataFrame(v).rank(axis=1, pct=True).values - .5).astype(np.float16)


def panel(kind):
    t0 = time.time()
    oos_test.patch(kind)
    K = pd.read_pickle(bm.BASE / "best.pkl")
    Z = pd.read_pickle(bm.BASE / "short_cache.pkl")
    T = pd.read_pickle(DIR / kind / "tiers.pkl")
    D, codes, d = K["D"], list(K["codes"]), K["D"]["dates"]
    assert list(Z["codes"]) == codes
    s0, n, m = D["start_i"], len(d), len(codes)
    f = lambda x: pd.DataFrame(np.asarray(x, dtype=np.float32), index=d, columns=codes)  # noqa: E731
    fac = store.read_meta("factors").set_index("code")["factor"].reindex(codes).values
    has = np.isfinite(np.asarray(Z["r"], dtype=np.float32))
    c = f(Z["C"])
    F = c.ffill()
    qfq = F / fac
    X.update(o=f(Z["O"]), h=f(Z["H"]), l=f(Z["L"]), c=c, F=F, pc=f(Z["PC"]), r=f(Z["r"]), fmv=f(K["fmv"]), bp=f(K["bp"]), ep=f(K["ep"]), raw=f(F.values / T["F"]), U=pd.DataFrame(K["univ"], index=d, columns=codes))
    X["amt"] = f(np.asarray(Z["V"], dtype=np.float64) * 100 * qfq.values)
    X["turn"] = X["amt"] / X["fmv"]
    X["tmv0"] = f(qfq.values * store.read_meta("shares").set_index("code").total_shares.reindex(codes).values)
    k = 1.0
    if (DIR / kind / "scale.parquet").exists():                                                  # 总市值按当时的股本（和 oos_test.point 同一份修正）
        w = pd.read_parquet(DIR / kind / "scale.parquet").drop_duplicates(["code", "when"], keep="last").pivot(index="when", columns="code", values="v").sort_index()
        w.index = pd.DatetimeIndex(w.index).astype(d.dtype)
        k = w.reindex(w.index.union(d)).ffill().reindex(d).reindex(columns=codes).fillna(1.0).values
    X["tmv"] = f(X["tmv0"].values / k)
    fin = fundpanel._read("fin_q").sort_values(["code", "period"]).copy()
    fin["avail"] = fin.period.map(fundpanel.avail_date)
    g = fin.groupby("code")
    fin["yoy"] = fin.dedt_q - g.dedt_q.shift(4)
    fin["ttm"] = g.rev_q.rolling(4).sum().values                                                 # 借 ttm 这个名字，才会按当时的股本修正
    aw = lambda q, col: f(fundpanel._asof_wide(q.dropna(subset=[col]), col, d, codes).values)  # noqa: E731
    X["yoy"], X["rev"] = aw(fin, "yoy"), aw(fin, "ttm")
    fin["yoy"] = fin.yoy - fin.groupby("code").yoy.shift(1)
    X["yoy2"] = aw(fin, "yoy")
    fin["revg"] = (fin.rev_q / g.rev_q.shift(4) - 1).where(g.rev_q.shift(4) > 0)
    X["revg"] = aw(fin, "revg")
    wk = [i for i in range(60, n - 1) if D["is_last"][i]]
    X["wk"] = wk
    print(kind, f"基础 {time.time() - t0:.0f}s", flush=True)
    with mp.get_context("fork").Pool(4) as pool:
        R = pool.map(_rank, list(FEAT), chunksize=1)
    U = X["U"].values[wk]
    ti, ji = np.nonzero(U)
    feats = np.stack([r[ti, ji] for r in R], axis=1)
    O = np.asarray(D["O"], dtype=np.float64)                                                      # 预测目标：第二天开盘买、20 个交易日后开盘卖的涨幅，在当天股票池里的排名
    y = np.full(U.shape, np.nan)
    for a, t in enumerate(wk):
        if t + 21 < n:
            e = np.where(np.isfinite(O[t + 21]), O[t + 21], D["C"][t + 20])
            y[a] = e / O[t + 1] - 1
    y = pd.DataFrame(np.where(U, y, np.nan)).rank(axis=1, pct=True).values - .5
    print(kind, f"特征 {feats.shape} {time.time() - t0:.0f}s", flush=True)
    # 各种排名：周末收盘排，第二天开盘买
    good, st = K["univ"] & ~K["lossy"], pd.read_pickle(DIR / kind / "st.pkl")
    wide = has & (np.cumsum(np.isfinite(c.values), 0) >= 120) & ~st & ~K["lossy"] & (X["raw"].values >= 2) & (_roll(X["amt"], 20, "mean").values >= 5e6) & np.isfinite(X["tmv"].values)
    p = lambda x, u, wks: pd.DataFrame(np.where(u[wks], np.asarray(x)[wks], np.nan)).rank(axis=1, pct=True).values  # noqa: E731
    W = [i for i in range(s0 - 1, n - 1) if D["is_last"][i]]
    dy = _yield(codes, d, X["raw"], F)
    v20, t20 = K["vol20"], K["turn"][20]
    S = {"SP": -K["rp"][W], "D1": -np.where(wide[W], X["tmv"].values[W], np.nan), "D2": -(p(X["tmv"], wide, W) + p(v20, wide, W) + p(t20, wide, W)),
         "E1": p(X["yoy"].values / X["tmv0"].values, good, W) - p(v20, good, W) - p(t20, good, W), "F1": np.where(dy[W] > 0, dy[W], np.nan)}
    has_dy = good & (dy > 0)
    S["F2"] = p(dy, has_dy, W) - p(v20, has_dy, W)
    el = {"SP": good, "D1": wide, "D2": wide, "E1": good, "F1": good, "F2": good}
    lists = {q: {t: _top(np.where(el[q][t], s[a], np.nan)) for a, t in enumerate(W)} for q, s in S.items()}
    info = {q: (float(np.median([len(v) for v in l.values()])), float(np.nanmedian([np.median(X["tmv"].values[t, v[:10]]) for t, v in l.items() if len(v)])) / 1e8) for q, l in lists.items()}
    pd.to_pickle(dict(d=d, codes=codes, s0=s0, wk=wk, ti=ti.astype(np.int32), ji=ji.astype(np.int32), feats=feats, y=y[ti, ji].astype(np.float32), lists=lists, L=X["l"].values, dy=dy[W].astype(np.float32), W=W), DIR / kind / "ideas.pkl")
    print(kind, "名单（每周候选数，前 10 名市值中位 亿）", {NAME[q]: (int(a), round(b, 1)) for q, (a, b) in info.items()}, f"{time.time() - t0:.0f}s")


def _top(s, n=60):
    r = np.argsort(-np.where(np.isfinite(s), s, -np.inf), kind="stable")[:n]
    return r[np.isfinite(s[r])]


def _yield(codes, d, raw, F):
    """过去 12 个月现金分红 ÷ 现在的股价。分红时的股价和现在的股价之间用后复权价换算，送股不会算错。"""
    out = np.zeros((len(d), len(codes)), np.float32)
    rv, Fv = raw.values, F.values
    for j, c in enumerate(codes):
        p = next((q for q in (DIR / "pre_bonus" / f"{c}.parquet", DIR / "dead_bonus" / f"{c}.parquet") if q.exists()), None)
        if p is None:
            continue
        b = pd.read_parquet(p)
        if "ex_date" not in b:
            continue
        for e, cash in zip(pd.to_datetime(b.ex_date), b.cash):
            if not cash > 0 or pd.isna(e) or e < d[0] or e > d[-1]:
                continue
            i = int(d.searchsorted(e))
            k = int(d.searchsorted(e + pd.Timedelta(days=365)))
            px = rv[max(i - 1, 0), j]
            if i < len(d) and px > 0:
                out[i:k, j] += cash / px * Fv[max(i - 1, 0), j] / Fv[i:k, j]
    return out


# ---------------------------------------------------------------- 丙：机器逐年滚动学习

LGB = dict(objective="regression", learning_rate=.05, num_leaves=31, min_data_in_leaf=1000, feature_fraction=.5, bagging_fraction=.5, bagging_freq=1, lambda_l2=10, num_threads=4, verbose=-1, seed=1)


def learn(first=2008, last=2026):
    """第 Y 年用的模型，只看 Y 年以前就能知道结果的样本。参数只有这一组，没有试别的。"""
    import lightgbm as lgb
    t0 = time.time()
    I = {k: pd.read_pickle(DIR / k / "ideas.pkl") for k in KIND}
    when = {k: pd.DatetimeIndex([I[k]["d"][t] for t in I[k]["wk"]]) for k in KIND}
    span = {"pre": ("2005", "2010"), "old": ("2011", "2016"), "full": ("2017", "2026")}
    xs, ys, ds, src = [], [], [], []
    for k in KIND:
        w = when[k][I[k]["ti"]]
        keep = (w.year >= int(span[k][0])) & (w.year <= int(span[k][1]))
        xs.append(I[k]["feats"][keep].astype(np.float32)); ys.append(I[k]["y"][keep]); ds.append(w[keep].values)
        src.append(np.stack([np.full(keep.sum(), KIND.index(k)), I[k]["ti"][keep], I[k]["ji"][keep]], 1))
        I[k].pop("feats")
    x, y, day, src = np.concatenate(xs), np.concatenate(ys), np.concatenate(ds), np.concatenate(src)
    del xs, ys
    yr, uq = pd.DatetimeIndex(day).year.values, np.unique(day)
    odd = np.isin(day, uq[::2])                                                                    # 相邻两周的目标重叠很多，树模型隔一周取一次，快一倍
    print(f"样本 {x.shape} {time.time() - t0:.0f}s", flush=True)
    score, imp = np.full(len(y), np.nan, np.float32), np.zeros(x.shape[1])
    for Y in range(first, last + 1):
        tr = (day + np.timedelta64(36, "D") < np.datetime64(f"{Y}-01-01")) & np.isfinite(y)
        te = yr == Y
        a, b = x[tr], y[tr]
        w = np.linalg.solve(a.T @ a + .01 * len(a) * np.eye(a.shape[1]) * a.var(), a.T @ b)
        g = lgb.train(LGB, lgb.Dataset(x[tr & odd], y[tr & odd]), 300)
        imp += g.feature_importance("gain") / g.feature_importance("gain").sum()
        r = pd.DataFrame({"d": day[te], "a": x[te] @ w, "b": g.predict(x[te])})
        score[te] = (r.groupby("d").a.rank(pct=True) + r.groupby("d").b.rank(pct=True)).values
        q = pd.DataFrame({"d": day[te], "s": score[te], "a": r.a.values, "b": r.b.values, "y": y[te]}).dropna()
        ic = [q.groupby("d").apply(lambda z, c=c: z[c].corr(z.y, method="spearman")).mean() for c in "sab"]
        print(f"{Y} 训练 {tr.sum():,} 行，预测和实际的相关：合起来 {ic[0]:+.3f}（回归 {ic[1]:+.3f}，树 {ic[2]:+.3f}） {time.time() - t0:.0f}s", flush=True)
    print("最有用的指标", [k for k, _ in sorted(zip(FEAT, imp), key=lambda z: -z[1])[:14]])
    for i, k in enumerate(KIND):
        o, full, W = {}, {}, set(I[k]["W"])
        z = pd.DataFrame({"t": np.array(I[k]["wk"])[src[src[:, 0] == i, 1]], "j": src[src[:, 0] == i, 2], "s": score[src[:, 0] == i]}).dropna()
        for t, q in z.groupby("t"):
            if t in W:
                o[int(t)] = q.sort_values("s", ascending=False, kind="stable").j.values[:400]
                full[int(t)] = (q.j.values, q.s.values.astype(np.float32))
        pd.to_pickle(o, DIR / k / "ml_list.pkl")
        pd.to_pickle(full, DIR / k / "ml_score.pkl")
        print(k, "有名单的周", len(o))


# ---------------------------------------------------------------- 5 万元账户

def model():
    """用到今天为止所有知道结果的样本训练一份，存进仓库（研究缓存在容器里，回收就没了）。参数和 learn() 一样。"""
    import json

    import lightgbm as lgb
    xs, ys = [], []
    for k, (a, b) in zip(KIND, (("2005", "2010"), ("2011", "2016"), ("2017", "2026"))):
        I = pd.read_pickle(DIR / k / "ideas.pkl")
        w = pd.DatetimeIndex([I["d"][t] for t in I["wk"]])[I["ti"]]
        m = (w.year >= int(a)) & (w.year <= int(b)) & np.isfinite(I["y"])
        xs.append(I["feats"][m].astype(np.float32)); ys.append(I["y"][m])
        odd = I["ti"][m] % 2 == 0
        xs[-1], ys[-1] = xs[-1][odd], ys[-1][odd]
    x, y = np.concatenate(xs), np.concatenate(ys)
    w = np.linalg.solve(x.T @ x + .01 * len(x) * np.eye(x.shape[1]) * x.var(), x.T @ y)
    g = lgb.train(LGB, lgb.Dataset(x, y, feature_name=[f"f{i}" for i in range(x.shape[1])]), 300)
    out = bm.ROOT / "data" / "models"
    out.mkdir(parents=True, exist_ok=True)
    g.save_model(out / "pick_20261224.txt")
    (out / "pick_20261224.json").write_text(json.dumps({"trained": "2026-12-24", "rows": len(y), "features": list(FEAT), "ridge": [round(float(v), 6) for v in w],
                                                        "note": "特征：每个周末在股票池里的百分位排名减 0.5，没有数据记 0；预测：之后 20 个交易日涨幅的排名；最终分数 = 岭回归和树模型各自的百分位排名相加。做法见 scripts/ideas.py。"}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(y):,} 行，模型 {(out / 'pick_20261224.txt').stat().st_size / 1024:.0f} KB")
    z = sorted(zip(FEAT, w), key=lambda q: q[1])
    print("越高越不好：", [(a, round(float(b), 3)) for a, b in z[:9]])
    print("越高越好：", [(a, round(float(b), 3)) for a, b in z[::-1][:9]])


def pick(kind):
    ct.load(kind)
    I = pd.read_pickle(DIR / kind / "ideas.pkl")
    L = I["lists"] | {"ML": pd.read_pickle(DIR / kind / "ml_list.pkl")}
    d, s0 = I["d"], I["s0"]
    assert all((ct.G["SP"][t][:30] == L["SP"][t][:30]).all() for t in ct.G["SP"])                 # 重新排的简单做法和原来完全一样
    jobs = [(q, s, i) for q in L if q != "ML" for s in (s0,) for i in range(4)]
    s1 = int(d.searchsorted(pd.Timestamp("2008-01-01"))) if kind == "pre" else s0                   # 机器从 2008 年开始有预测，对照也从那天开始
    jobs += [(q, s1, i) for q in ("ML", "SP") for i in range(4) if q == "ML" or s1 != s0]
    global _pick

    def _pick(a):
        q, s, i = a
        ct.G["SP"], ct.G["s0"] = L[q], s
        cv, cost, expo, nb = ct.one(({"SP": 10}, CAP, i))
        return pd.Series(cv / CAP, index=d[s:]), cost, expo, nb
    with mp.get_context("fork").Pool(2) as pool:
        R = pool.map(_pick, jobs, chunksize=1)
    out = {}
    for (q, s, i), r in zip(jobs, R):
        out.setdefault((q, "08" if s != s0 else ""), []).append(r)
    pd.to_pickle(out, DIR / kind / "ideas_pick.pkl")
    for (q, z), v in out.items():
        print(kind, NAME[q] + (" 从 2008 年起" if z else ""), one_line([x[0] for x in v]), f"手续费 {np.median([x[1] for x in v]):.1%} 每年买 {np.median([x[3] for x in v]):.0f} 笔", flush=True)


def one_line(cvs):
    y = lambda c: (c.index[-1] - c.index[0]).days / 365.25  # noqa: E731
    g, m = [c.iloc[-1] ** (1 / y(c)) - 1 for c in cvs], [(c / c.cummax() - 1).min() for c in cvs]
    return f"年化 {np.median(g):+.1%}（{min(g):+.1%}~{max(g):+.1%}）回撤 {np.median(m):.0%}"


# ---------------------------------------------------------------- 乙、辛

def nomkt(kind):
    """A 的名单，去掉大盘均线那一条。准备数据的办法和 risk.py 的 ma() 一样：走到开进程池那一步就停，不写任何报告。"""
    import contextlib
    import io
    import shutil
    import tempfile
    from pathlib import Path

    import backtest as bt
    import oos_abc
    from screener import abc_rules
    main0 = bt.main

    class Ready(Exception):
        pass

    def stop(*_, **__):
        raise Ready

    def main():
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            (r / "reports").mkdir()
            shutil.copy(bt.ROOT / "config.yaml", r / "config.yaml")
            bt.ROOT, bt.mp_.get_context = r, lambda *_: type("P", (), {"Pool": staticmethod(stop)})()
            with contextlib.suppress(Ready):
                main0()
            cfg = bt.yaml.safe_load((r / "config.yaml").read_text(encoding="utf-8"))
        rule0 = abc_rules.rule_of(cfg, "A")
        form = bt.form_of("A", tuple(bt.OFF[x] for x in cfg["strategies"]["A"].get("skip") or []))
        out = {}
        for key, rule in (("A", rule0), ("A0", {a: b for a, b in rule0.items() if a != "market_ma"})):
            B, r = abc_rules.buys(form, rule, bt.G["X"]), abc_rules.select(form, rule, bt.G["X"])[1]
            out[key] = {int(t): np.flatnonzero(B[t])[np.argsort(r[t, np.flatnonzero(B[t])], kind="stable")] for t in np.flatnonzero(B.any(1)) if t >= bt.G["start_i"]}
        pd.to_pickle(out, DIR / kind / "abc_nomkt.pkl")
        raise Ready
    bt.main = main
    with contextlib.suppress(Ready), contextlib.redirect_stdout(io.StringIO()):
        oos_abc.main(kind)
    o, old = pd.read_pickle(DIR / kind / "abc_nomkt.pkl"), pd.read_pickle(DIR / kind / "abc.pkl")["A"]
    assert set(o["A"]) == set(old) and all((o["A"][t] == old[t]).all() for t in old)                # 保留均线时和正式名单完全一样
    print(kind, f"A 的信号：有均线 {sum(map(len, o['A'].values()))} 个，去掉均线 {sum(map(len, o['A0'].values()))} 个")


def sim(parts, cap, seed, buy="open", sell="open", buf=None, nobuy=None, every=4):
    """和 capital_tiers.one 一样的账户，多两种成交方式：buy="limit" 每天挂前收盘价低 2% 的买单，定期调仓的一直挂到下次调仓；sell="close" 卖单在第二天收盘成交，腾出来的钱第三天才能买。
    buf：机器选的股票跌出前几名才卖；nobuy：哪些天定期调仓只卖不买（机器用）。"""
    G = ct.G
    O, C, H, L, F, lim, d, s0, star, gem = (G[k] for k in ("O", "C", "H", "L", "F", "lim", "dates", "s0", "star", "gem"))
    n, rng, wk = len(d), np.random.default_rng(abs(seed)), set(G["wk"][seed % every::every])
    right = ~star & ~gem if cap < 1e5 else ~star if cap < 5e5 else np.ones(len(star), bool)
    SL, ST, CM, MF = ct.SL, ct.ST, ct.CM, ct.MF
    fee = lambda x: max(x * CM, MF)  # noqa: E731
    P = [dict(ct.RULE[k], k=k, slots=s, cash=cap / len(parts), pos={}, sell=set(), buy=[], got=0, tried=0) for k, s in parts.items()]
    val = lambda p, j, t, px: p[0] * px[t, j] / p[3]  # noqa: E731
    eqs = lambda q, t: q["cash"] + sum(val(p, j, t, C) for j, p in q["pos"].items())  # noqa: E731
    cv, last = np.empty(n - s0), s0

    def do_sell(q, t, X):
        for j in list(q["sell"]):
            lo = C[t - 1, j] * (1 - lim[j] + .003)
            if not np.isfinite(O[t, j]) or H[t, j] <= lo or (X is C and C[t, j] <= lo):
                continue
            x = val(q["pos"].pop(j), j, t, X) * (1 - SL)
            q["cash"] += x - fee(x) - x * ST
            q["sell"].discard(j)
    for t in range(s0 - 1, n):
        if t >= s0:
            for q in P:
                pe = eqs(q, t - 1)
                if sell == "open":
                    do_sell(q, t, O)
                left = []
                for j in q["buy"]:
                    if len(q["pos"]) >= q["slots"]:
                        if sell == "close" and q["sell"]:
                            left.append(j)                                         # 位置还没腾出来，明天再买
                            continue
                        break
                    if j in q["pos"] or not np.isfinite(O[t, j]) or O[t, j] >= C[t - 1, j] * (1 + lim[j] - .003):
                        continue
                    px0, slip = O[t, j], SL
                    if buy == "limit":
                        q["tried"] += 1
                        want = C[t - 1, j] * .98
                        if not (np.isfinite(L[t, j]) and L[t, j] <= want):
                            left.append(j)
                            continue
                        px0, slip = min(O[t, j], want), 0.0                         # 限价单按挂的价成交，没有滑点
                        q["got"] += 1
                    px, per = px0 / F[t, j] * (1 + slip), min(pe / q["slots"], q["cash"])
                    sh = int((per - max(per * CM, MF)) / px // 100 * 100)
                    if sh < (200 if star[j] else 100):
                        if sell == "close" and q["sell"]:
                            left.append(j)
                        continue
                    q["cash"] -= sh * px + fee(sh * px)
                    q["pos"][j] = [sh, px0, t, F[t, j]]
                q["buy"] = left if (buy == "limit" and q["k"] in ("AN", "SP")) or sell == "close" else []
                if sell == "close":
                    do_sell(q, t, C)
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
            if q["k"] in ("AN", "SP", "ML"):
                if t not in wk and t != s0 - 1:
                    continue
                r = G[q["k"]].get(t)
                if r is None:
                    continue
                zone = r[:9] if q["k"] == "AN" else r[:buf] if q["k"] == "ML" and buf else r[:3 * q["slots"]]
                q["sell"] |= {j for j in q["pos"] if j not in set(zone)}
                src = r[:3] if q["k"] == "AN" else zone
                q["buy"] = [] if q["k"] == "ML" and nobuy is not None and nobuy[t] else [j for j in src if j not in q["pos"] and ok(j)][:max(free(), 0)]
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
                q["buy"] = list(rng.permutation(z))[:free()]
    return cv, sum(q["got"] for q in P) / max(sum(q["tried"] for q in P), 1)


def rich(d):
    """每天看：上个月底全市场市净率中位数，是不是高于它自己从 2005 年到那时的中位数。"""
    pb = pd.read_pickle(DIR / "pb_month.pkl")
    pb.index = pd.PeriodIndex(pb.index, freq="M")
    x = (pb > pb.expanding(12).median())
    return x.reindex(d.to_period("M") - 1).fillna(False).values.astype(bool)


BUF, AVOID = (30, 100, 200), ("不避", "弱时不买新的", "防火门")


def ready(kind):
    """第二轮和运气检验共用：名单、大盘状态、从哪天开始。机器从 2008 年开始有预测，第一段统一从 2008 年算。"""
    from screener import strategy
    ct.load(kind)
    ct.RULE["ML"] = dict(slots=10)
    I = pd.read_pickle(DIR / kind / "ideas.pkl")
    G, d = ct.G, ct.G["dates"]
    G["L"] = np.asarray(I["L"], dtype=np.float64)
    G["ML0"] = pd.read_pickle(DIR / kind / "ml_list.pkl")
    if kind == "pre":
        G["s0"] = int(d.searchsorted(pd.Timestamp("2008-01-01")))
    ok = strategy.market_state(__import__("risk").hs300(), 20)["ok"].reindex(d).ffill().fillna(False).values.astype(bool)
    bar, none = rich(d) & ~ok, np.array([], dtype=int)
    G["weak"] = ~ok
    G["ML1"], G["SP0"] = {t: none if bar[t] else v for t, v in G["ML0"].items()}, G["SP"]
    G["SP1"] = {t: none if bar[t] else v for t, v in G["SP"].items()}
    return I, d


def round2(kind):
    I, d = ready(kind)
    G, s0 = ct.G, ct.G["s0"]
    V = {f"机器 前{b} {a}": ({"ML": 10}, b, a, "SP0", 4) for b in BUF for a in AVOID}
    V |= {"简单": ({"SP": 10}, 0, "", "SP0", 4), "简单（防火门）": ({"SP": 10}, 0, "", "SP1", 4), "A+简单": ({"A": 5, "SP": 5}, 0, "", "SP0", 24), "A+简单（防火门）": ({"A": 5, "SP": 5}, 0, "", "SP1", 24), "A": ({"A": 5}, 0, "", "SP0", 24)}
    V |= {f"机器+简单（防火门） 前{b} {a}": ({"ML": 5, "SP": 5}, b, a, "SP1", 4) for b in BUF for a in AVOID}
    V |= {f"机器+A 前{b} {a}": ({"ML": 5, "A": 5}, b, a, "SP1", 12) for b in BUF for a in AVOID}
    V |= {f"机器+简单（防火门）+A 前{b} {a}": ({"ML": 4, "SP": 4, "A": 4}, b, a, "SP1", 12) for b in BUF for a in AVOID}
    jobs = [(v, i) for v in V for i in range(V[v][4])]
    global _r2

    def _r2(x):
        v, i = x
        parts, b, a, sp, _ = V[v]
        ct.G.update(ML=G["ML1"] if a == "防火门" else G["ML0"], SP=G[sp])
        return pd.Series(sim(parts, CAP, i, buf=b, nobuy=G["weak"] if a == "弱时不买新的" else None)[0] / CAP, index=d[s0:])
    with mp.get_context("fork").Pool(4 if kind == "full" else 2) as pool:
        R = pool.map(_r2, jobs, chunksize=2)
    out = {}
    for (v, _), r in zip(jobs, R):
        out.setdefault(v, []).append(r)
    pd.to_pickle(out, DIR / kind / "ideas_r2.pkl")
    print(kind, len(jobs), "次模拟")


def round3(kind):
    """多久看一次 × 打分方式。混合打分：机器排名和简单做法排名（都在当周股票池里换成 0~1）相加，只在两边都有名次的股票里排。"""
    oos_test.patch(kind)
    rp = pd.read_pickle(bm.BASE / "best.pkl")
    good, sp = rp["univ"] & ~rp["lossy"], -rp["rp"]
    del rp
    I, d = ready(kind)
    G, s0 = ct.G, ct.G["s0"]
    full = pd.read_pickle(DIR / kind / "ml_score.pkl")
    none, mixd = np.array([], dtype=int), {}
    for t, (j, s) in full.items():
        ok = good[t, j] & np.isfinite(sp[t, j])
        r = pd.Series(s[ok]).rank(pct=True).values + pd.Series(sp[t, j[ok]]).rank(pct=True).values
        mixd[t] = none if not len(G["ML1"][t]) else j[ok][np.argsort(-r, kind="stable")][:400]
    jobs = [(m, f, i) for m in ("机器", "机器+低波动打分") for f in (4, 8, 12) for i in range(f)]
    global _r3

    def _r3(x):
        m, f, i = x
        ct.G["ML"] = G["ML1"] if m == "机器" else mixd
        return pd.Series(sim({"ML": 10}, CAP, i, buf=30, every=f)[0] / CAP, index=d[s0:])
    with mp.get_context("fork").Pool(2) as pool:
        R = pool.map(_r3, jobs, chunksize=2)
    out = {}
    for (m, f, _), r in zip(jobs, R):
        out.setdefault(f"{m} 每 {f} 周", []).append(r)
    old = pd.read_pickle(DIR / kind / "ideas_r2.pkl")["机器 前30 防火门"]
    assert all(np.allclose(a, b) for a, b in zip(old, out["机器 每 4 周"]))                            # 和第二轮一分不差
    pd.to_pickle(out, DIR / kind / "ideas_r3.pkl")
    print(kind, len(jobs), "次模拟")


def half(kind):
    """一半钱买股票时，股票部分只有 2.5 万：A 和简单做法各 3 只，带不带防火门各一份；三策略也按 2.5 万算一份。从每段的第一天算起。"""
    ready(kind)
    G = ct.G
    if kind == "pre":
        G["s0"] = int(G["dates"].searchsorted(pd.Timestamp("2007-01-01")))
    d, s0 = G["dates"], G["s0"]
    V = {"A+简单 5 万": ({"A": 5, "SP": 5}, CAP, "SP0"), "A+简单（防火门） 5 万": ({"A": 5, "SP": 5}, CAP, "SP1"), "A+简单 2.5 万": ({"A": 3, "SP": 3}, CAP // 2, "SP0"), "A+简单（防火门） 2.5 万": ({"A": 3, "SP": 3}, CAP // 2, "SP1"), "三策略 2.5 万": ({"JS": 3, "DL": 3, "AN": 2}, CAP // 2, "SP0")}
    global _hf

    def _hf(x):
        parts, cap, sp = V[x[0]]
        ct.G["SP"] = G[sp]
        return pd.Series(sim(parts, cap, x[1])[0] / cap, index=d[s0:])
    jobs = [(v, i) for v in V for i in range(24)]
    with mp.get_context("fork").Pool(2) as pool:
        R = pool.map(_hf, jobs, chunksize=2)
    out = {}
    for (v, _), r in zip(jobs, R):
        out.setdefault(v, []).append(r)
    pd.to_pickle(out, DIR / kind / "ideas_half.pkl")
    print(kind, {v: one_line(r) for v, r in out.items()})


def show3():
    V = pd.read_pickle(DIR / "full" / "ideas_r3.pkl")
    E = {v: chain("ideas_r3.pkl", v, len(V[v])) for v in V}
    txt = lambda q: f"年化 {q.cagr:+.1%} 回撤 {q.mdd:.0%} 夏普 {q.sharpe:.2f} 最久没回本 {q.under:.1f} 年"  # noqa: E731
    S = {v: seg(E[v], "2008", "2016") for v in V}
    for v in sorted(V, key=lambda v: -S[v].sharpe):
        print("  2008–2016", v, txt(S[v]))
    best = max(V, key=lambda v: S[v].sharpe)
    R2 = pd.read_pickle(DIR / "full" / "ideas_r2.pkl")
    C = {v: chain("ideas_r2.pkl", v, len(R2[v])) for v in ("简单", "A+简单", "机器 前30 防火门")}
    print("选中：", best, "\n  2017 至今", txt(seg(E[best], "2017", "2026")), "\n  19 年", txt(seg(E[best], "2008", "2026")))
    for w in C:
        print(f"  比 {w}（2017 至今 {txt(seg(C[w], '2017', '2026'))}）：t 值 2008–2016 {tdiff(E[best], C[w], '2008', '2016'):+.1f}，2017 至今 {tdiff(E[best], C[w], '2017', '2026'):+.1f}，合计 {tdiff(E[best], C[w], '2008', '2026'):+.1f}")
    return best


def luck(kind, runs=200):
    """在同一个股票池里随便挑：每次给每只股票一个固定的随机分数，按分数拿 10 只，4 周看一次。它几乎不换股票、成本更低，所以这样比对机器偏严。"""
    I, d = ready(kind)
    G, s0 = ct.G, ct.G["s0"]
    U = pd.DataFrame({"t": np.array(I["wk"])[I["ti"]], "j": I["ji"]}).groupby("t").j.apply(np.array)
    global _lk

    def _lk(i):
        z = np.random.default_rng(1000 + i).random(len(I["codes"]))
        ct.G["ML"] = {t: U[t][np.argsort(z[U[t]])][:400] for t in G["ML0"]}
        return pd.Series(sim({"ML": 10}, CAP, i, buf=400)[0] / CAP, index=d[s0:])
    with mp.get_context("fork").Pool(2) as pool:
        R = pool.map(_lk, range(runs), chunksize=4)
    pd.to_pickle(R, DIR / kind / "ideas_luck.pkl")
    y = (d[-1] - d[s0]).days / 365.25
    g = np.array([r.iloc[-1] ** (1 / y) - 1 for r in R])
    print(kind, f"随便挑 {runs} 次：中位 {np.median(g):+.1%}，最好的 5% {np.quantile(g, .95):+.1%}，最好 {g.max():+.1%}")


def chain(k, n, runs):
    """三段（2008 年起）接起来，每种运气一条日净值。"""
    X_ = {q: pd.read_pickle(DIR / q / k) for q in KIND}
    out = []
    for i in range(runs):
        s, base = [], 1.0
        for q in KIND:
            v = X_[q][n]
            c = v[i % len(v)] * base
            s.append(c)
            base = c.iloc[-1]
        out.append(pd.concat(s))
    return out


def seg(es, a, b):
    """一段时间里的年化、最大回撤、夏普、最久没创新高，取各种运气的中位数。"""
    import risk
    q = []
    for e in es:
        m = risk.months(e)[a:b]
        p = e[:str(int(a) - 1)]
        x = e[a:b] / (p.iloc[-1] if len(p) else 1.0)
        y = ((x.index[-1] - x.index[0].replace(day=1)).days + 1) / 365.25
        q.append(dict(cagr=x.iloc[-1] ** (1 / y) - 1, mdd=(x / x.cummax().clip(lower=1)).min() - 1, sharpe=(m - risk.CASH).mean() / m.std() * 12 ** .5, under=risk.under(x) / 12))
    return pd.DataFrame(q).median()


def tdiff(a, b, x, y):
    """两种做法每月收益差的 t 值（各种运气先平均）。"""
    import risk
    f = lambda es: pd.concat([np.log1p(risk.months(e)) for e in es], axis=1).mean(axis=1)[x:y]  # noqa: E731
    d = (f(a) - f(b)).dropna()
    return d.mean() / d.std() * len(d) ** .5


def show():
    V = list(pd.read_pickle(DIR / "full" / "ideas_r2.pkl"))
    n = {v: len(pd.read_pickle(DIR / "full" / "ideas_r2.pkl")[v]) for v in V}
    E = {v: chain("ideas_r2.pkl", v, n[v]) for v in V}
    txt = lambda q: f"年化 {q.cagr:+.1%} 回撤 {q.mdd:.0%} 夏普 {q.sharpe:.2f} 最久没回本 {q.under:.1f} 年"  # noqa: E731
    pick1 = [v for v in V if v.startswith("机器 ")]
    S1 = {v: seg(E[v], "2008", "2016") for v in pick1}
    print("第一步 机器的 9 种用法，只看 2008–2016")
    for v in sorted(pick1, key=lambda v: -S1[v].sharpe):
        print("  ", v, txt(S1[v]))
    best = max(pick1, key=lambda v: S1[v].sharpe)
    tail = best[len("机器 "):]
    pick2 = [f"机器+简单（防火门） {tail}", f"机器+A {tail}", f"机器+简单（防火门）+A {tail}", "A+简单（防火门）"]
    print(f"选中：{best}\n第二步 4 种搭配，只看 2008–2016")
    S2 = {v: seg(E[v], "2008", "2016") for v in pick2 + ["A+简单"]}
    for v in S2:
        print("  ", v, txt(S2[v]))
    b2 = max(pick2, key=lambda v: S2[v].sharpe)
    print(f"选中：{b2}\n第三步 拿 2017 年以后验证")
    for v in dict.fromkeys([best, b2, "机器 前30 不避", "简单", "简单（防火门）", "A", "A+简单", "A+简单（防火门）"]):
        a, b, c = seg(E[v], "2008", "2010"), seg(E[v], "2011", "2016"), seg(E[v], "2017", "2026")
        print("  ", v, "| 2008–2010", f"{a.cagr:+.1%}/{a.mdd:.0%}", "| 2011–2016", f"{b.cagr:+.1%}/{b.mdd:.0%}", "| 2017 至今", txt(c), "| 19 年", txt(seg(E[v], "2008", "2026")))
    for v, w in ((best, "简单"), (best, "A+简单"), (b2, "A+简单"), ("简单（防火门）", "简单"), ("A+简单（防火门）", "A+简单")):
        print(f"   {v} 比 {w}：每月收益差的 t 值 2008–2016 {tdiff(E[v], E[w], '2008', '2016'):+.1f}，2017 至今 {tdiff(E[v], E[w], '2017', '2026'):+.1f}，合计 {tdiff(E[v], E[w], '2008', '2026'):+.1f}")
    L = {k: pd.read_pickle(DIR / k / "ideas_luck.pkl") for k in KIND if (DIR / k / "ideas_luck.pkl").exists()}
    for k, r in L.items():
        y = lambda c: (c.index[-1] - c.index[0]).days / 365.25  # noqa: E731
        g = np.array([c.iloc[-1] ** (1 / y(c)) - 1 for c in r])
        m = np.median([c.iloc[-1] ** (1 / y(c)) - 1 for c in pd.read_pickle(DIR / k / "ideas_r2.pkl")[best]])
        print(f"   运气检验 {k}：随便挑 {len(g)} 次中位 {np.median(g):+.1%}，最好 {g.max():+.1%}；机器 {m:+.1%}，超过其中 {(g < m).mean():.1%}")


def verdict():
    """第一轮：挑股票的（丙丁戊己）和改时机的（乙辛），逐段和对照比，按写好的标准判定。"""
    SEGS = (("2007", "2010"), ("2011", "2016"), ("2017", "2026"))
    P = {k: pd.read_pickle(DIR / k / "ideas_pick.pkl") for k in KIND}
    T = {k: pd.read_pickle(DIR / k / "ideas_timing.pkl") for k in KIND}

    def join(parts, runs):
        out = []
        for i in range(runs):
            s, base = [], 1.0
            for v in parts:
                c = v[i % len(v)] * base
                s.append(c)
                base = c.iloc[-1]
            out.append(pd.concat(s))
        return out
    g = lambda q, z="": join([[x[0] for x in (P[k].get((q, z)) if k == "pre" and z else P[k][(q, "")])] for k in KIND], 4)  # noqa: E731
    tm = lambda n, v: join([T[k][(n, v)] for k in KIND], len(T["full"][(n, v)]))  # noqa: E731
    rows = [(NAME[q], g(q, "08" if q == "ML" else ""), g("SP", "08" if q == "ML" else "")) for q in ("ML", "D1", "D2", "E1", "F1", "F2")]
    rows += [(f"{v}（{n}）", tm(n, v), tm(n, "原来")) for n, v in T["full"] if v != "原来"]
    for n, a, b in rows:
        o, good = [], True
        for x, y in SEGS:
            x = "2008" if n.startswith("丙") and x == "2007" else x
            p, q = seg(a, x, y), seg(b, x, y)
            good &= p.cagr >= q.cagr - .01 and p.mdd >= q.mdd - .02
            o.append(f"{p.cagr:+.1%}/{p.mdd:.0%}（对照 {q.cagr:+.1%}/{q.mdd:.0%}）")
        t = tdiff(a, b, "2007", "2026")
        print(f"{n:<16}", "  ".join(o), f"三段{'都过' if good else '没过'} t {t:+.1f}", flush=True)


def timing(kind):
    from screener import strategy
    ct.load(kind)
    I = pd.read_pickle(DIR / kind / "ideas.pkl")
    ct.G["L"] = np.asarray(I["L"], dtype=np.float64)
    d, s0 = ct.G["dates"], ct.G["s0"]
    ok = strategy.market_state(__import__("risk").hs300(), 20)["ok"].reindex(d).ffill().fillna(False).values.astype(bool)
    ri = rich(d)
    bar = ri & ~ok                                                                                  # 贵，而且大盘弱
    A0, keep = pd.read_pickle(DIR / kind / "abc_nomkt.pkl")["A0"], {k: ct.G[k] for k in ("JS", "DL", "AN", "SP", "sigA")}
    none = np.array([], dtype=int)
    new = {k: {t: v for t, v in keep[k].items() if not bar[t]} for k in ("JS", "DL")} | {k: {t: none if bar[t] else v for t, v in keep[k].items()} for k in ("AN", "SP")} | {"sigA": {t: v for t, v in A0.items() if not bar[t]}}
    print(kind, f"偏贵的天数 {ri[s0:].mean():.0%}，大盘弱 {(~ok)[s0:].mean():.0%}，又贵又弱 {bar[s0:].mean():.0%}")
    for p in ({"SP": 10}, {"A": 5}, {"JS": 3, "DL": 3, "AN": 2}):                                    # 默认成交方式必须和原来的模拟器一分不差
        a, b = ct.one((p, CAP, 1))[0], sim(p, CAP, 1)[0]
        assert np.allclose(a, b, rtol=1e-12), (p, np.abs(a / b - 1).max())
    W = {"简单做法": ({"SP": 10}, 4), "A 低波回调": ({"A": 5}, 24), "三策略组合": ({"JS": 3, "DL": 3, "AN": 2}, 24)}
    jobs = [(n, "原来", i) for n in W for i in range(W[n][1])] + [(n, "乙 贵才看均线", i) for n in W for i in range(W[n][1])] + [(n, v, i) for n in ("简单做法", "A 低波回调") for v in ("辛1 挂低 2% 买", "辛2 收盘卖") for i in range(W[n][1])]
    global _tm

    def _tm(a):
        n, v, i = a
        ct.G.update(new if v[0] == "乙" else keep)
        cv, hit = sim(W[n][0], CAP, i, buy="limit" if "挂低" in v else "open", sell="close" if "收盘卖" in v else "open")
        return pd.Series(cv / CAP, index=d[s0:]), hit
    with mp.get_context("fork").Pool(2) as pool:
        R = pool.map(_tm, jobs, chunksize=2)
    out = {}
    for (n, v, i), r in zip(jobs, R):
        out.setdefault((n, v), []).append(r)
    pd.to_pickle({k: [x[0] for x in v] for k, v in out.items()}, DIR / kind / "ideas_timing.pkl")
    for (n, v), r in out.items():
        print(kind, n, v, one_line([x[0] for x in r]), f"挂单成交率 {np.mean([x[1] for x in r]):.0%}" if "挂低" in v else "", flush=True)


if __name__ == "__main__":
    c, *a = sys.argv[1:]
    {"panel": lambda: panel(a[0]), "learn": learn, "pick": lambda: pick(a[0]), "nomkt": lambda: nomkt(a[0]), "timing": lambda: timing(a[0]), "round2": lambda: round2(a[0]), "luck": lambda: luck(a[0]), "show": show, "round3": lambda: round3(a[0]), "show3": show3, "verdict": verdict, "half": lambda: half(a[0]), "model": model}[c]()
