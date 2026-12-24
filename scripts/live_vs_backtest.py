"""实盘选股程序（screener/ 里的模块）和回测用的名单是不是同一套规则：把实盘程序放回历史上的某一天去选股，和回测那天的名单逐只比。

    python scripts/live_vs_backtest.py prep                 # 读全部行情，存成宽表（约 1 分钟）
    python scripts/live_vs_backtest.py run [抽几天] [种子]   # 每个策略抽几天对照
    python scripts/live_vs_backtest.py run 12 1 ML          # 机器选股（先跑过 ideas.py panel full）
数据用 oos_test.py 的 full（2016 年至今，含退市股）；回测名单来自 capital_tiers.py prep full 的 tiers.pkl。
给实盘程序的是那一天真正能看到的东西：当天的复权因子、当天的总股本、按法定披露截止日已经公布的财报；ST 用同一份价格推断的结果。
这样回测里偷看未来的地方会直接对不上。第一版（2026-12-24 上午）两边都用了现在的复权因子和股本，没发现总市值把以后的分红也算进去了。
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd
import yaml

import oos_test
from backtest_main import ROOT
from oos_fetch import DIR
from screener import anchor, duli, fundpanel, jingshui, machine, simple, store, strategy, valuation
from screener.fundamentals import avail_date

F = DIR / "full" / "wide.pkl"
G = {}
WIN = 420                     # 实盘每天读 620 个自然日的行情，约 420 个交易日


def prep():
    t0 = time.time()
    oos_test.point("full")
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    w = strategy.to_wide(store.load_daily())
    c = w["close"]
    fac = store.read_meta("factors").set_index("code")["factor"].reindex(c.columns)
    fund = fundpanel.build(c.index, c.columns, c / fac.values, cfg, live=False)
    ft = store.hist_wide("factor", c.index, c.columns).bfill().fillna(fac)                       # 当天的复权因子
    v = pd.read_parquet(DIR / "full" / "scale.parquet").drop_duplicates(["code", "when"], keep="last").pivot(index="when", columns="code", values="v").sort_index()
    v.index = pd.DatetimeIndex(v.index).astype(c.index.dtype)
    v = v.reindex(v.index.union(c.index)).ffill().reindex(c.index).reindex(columns=c.columns).fillna(1.0)
    tot = store.read_meta("shares").set_index("code")["total_shares"].reindex(c.columns).values * ft / (fac.values * v)      # 当天的总股本
    pd.to_pickle(dict(w=w, fac=fac, ft=ft.astype(np.float32), tot=tot.astype(np.float64), fund={k: fund[k] for k in ("float_mv", "unlock_bad", "loss_streak")}), F)
    print(f"宽表 {c.shape}，{time.time() - t0:.0f}s")


META, ASOF = store.read_meta, fundpanel._asof_wide                                    # ASOF：原版。oos_test.point 会换成"财报数字按当时股本修正"的版本，那是给"价格 × 现在的股本"配套的


def one(a):
    kind, t = a
    w0, fac, cfg, T, st, fin, ind_map, idx = (G[k] for k in ("w", "fac", "cfg", "T", "st", "fin", "ind", "idx"))
    day = w0["close"].index[t]
    s = slice(max(0, t - WIN), t + 1)
    w = {k: x.iloc[s] for k, x in w0.items()}
    w = {k: x.loc[:, w["close"].notna().any().values] for k, x in w.items()}
    codes = w["close"].columns
    f = {k: x.iloc[s].reindex(columns=codes) for k, x in G["fund"].items()}
    now, fac = fac.reindex(codes), G["ft"].iloc[t].reindex(codes).astype(float)
    qfq = w["close"] / fac.values
    w["volume"] = w["volume"] * (fac / now).values                                    # 成交量也换成当天的股数口径
    sh = pd.DataFrame({"code": codes, "total_shares": G["tot"].iloc[t].reindex(codes).values})
    store.read_meta = lambda k: sh if k == "shares" else META(k)
    seen = fin[fin["avail"] <= day].drop(columns="avail")
    fundpanel._read = lambda name: seen if name == "fin_q" else pd.DataFrame()       # 那一天能看到的财报
    names = pd.Series(np.where(st[t], "ST", ""), index=w0["close"].columns).reindex(codes)
    res = strategy.compute(w, names=names, factor=fac.reindex(codes), idx_close=idx[idx.index <= day], cfg=cfg, fund=f)
    pl = jingshui.pool(w, qfq, f, res, names, cfg)
    C = T["codes"]
    if kind == "JS":
        live = set(jingshui.signals(res, pl, cfg)[0])
        back = {C[j] for j in T["JS"][t]}
        return kind, day, live, back
    if kind == "AN":
        r = anchor.scores(w, qfq, f, res["amt20"], names, cfg)
        return kind, day, list(r.index[:9]), [C[j] for j in T["AN"][t][:9]]
    if kind == "SP":
        return kind, day, simple.ranks(pl, f, cfg), [C[j] for j in T["SP"][t]]
    if kind == "ML":                                                                  # 机器选股：两边用同一份模型，比的是指标算得一不一样
        I, a = G["I"], G["wk"][t]
        m = I["ti"] == a
        back = pd.DataFrame(I["feats"][m], index=[C[j] for j in I["ji"][m]], columns=list(machine.FEAT))
        fundpanel._asof_wide = ASOF                                                  # 这里的市值已经是当天的股本，不能再修正一遍
        live = machine.features(w, qfq, f, pl.index, shares=sh.set_index("code"))
        both = live.index.intersection(back.index)
        gap = (live.loc[both].astype(float) - back.loc[both].astype(float)).abs()
        return kind, day, (list(machine.score(live, cfg["machine"]["model"]).index[:30]), len(live), valuation.median_pb(w["close"], qfq, sh.set_index("code"))), (list(machine.score(back, cfg["machine"]["model"]).index[:30]), len(back), float(gap.values.mean()), gap.max().nlargest(3).round(2).to_dict())
    x = duli.scan(w, qfq, f, names, set(pl.index[pl["in_pool"]]), ind_map, cfg, live=False)
    return kind, day, (bool(x["signal"]), x["order"][:5], list(x["cand"].index)), (t in T["DL"], [C[j] for j in T["DL"].get(t, [])[:5]], [C[j] for j in T["DL"].get(t, [])])


def run(n=8, seed=1, only=None):
    t0 = time.time()
    oos_test.point("full")
    x = pd.read_pickle(F)
    fin = fundpanel._read("fin_q")
    fin["avail"] = fin["period"].map(avail_date)
    ix = store.read_meta("index").set_index("date")["close"].astype(float)
    ix.index = pd.to_datetime(ix.index)
    T = pd.read_pickle(DIR / "full" / "tiers.pkl")
    assert list(x["w"]["close"].columns) == list(T["codes"])
    G.update(w=x["w"], fac=x["fac"], ft=x["ft"], tot=x["tot"], fund=x["fund"], fin=fin, T=T, st=pd.read_pickle(DIR / "full" / "st.pkl"), idx=ix,
             ind=store.read_meta("industry").drop_duplicates("code").set_index("code")["industry"], cfg=yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")))
    rng = np.random.default_rng(seed)
    js = [t for t, v in T["JS"].items() if len(v)]
    c0 = T["dates"].searchsorted(pd.Timestamp("2020-08-24"))                          # 独立思考只比创业板改成 20% 涨跌停以后的：实盘程序按现在的涨跌停数家数
    quiet = [t for t in range(c0, len(T["dates"])) if t not in T["DL"]]
    pick = lambda q, k: [int(v) for v in rng.choice(q, size=min(k, len(q)), replace=False)]  # noqa: E731
    if only == "ML":
        I = pd.read_pickle(DIR / "full" / "ideas.pkl")
        G["I"], G["wk"] = I, {t: a for a, t in enumerate(I["wk"])}
        js = []
    jobs = [("ML", t) for t in pick([t for t in T["wk"][:-1] if t in G["wk"]], n)] if only == "ML" else [("JS", t) for t in pick(js, n)] + [("AN", t) for t in pick(T["wk"][:-1], n)] + [("SP", t) for t in pick(T["wk"][:-1], n)] + [("DL", t) for t in pick([t for t in sorted(T["DL"]) if t >= c0], n)] + [("DL", t) for t in pick(quiet, max(1, n // 4))]
    print(f"数据 {time.time() - t0:.0f}s，对照 {len(jobs)} 个日子", flush=True)
    with mp.get_context("fork").Pool(4) as p:
        R = p.map(one, jobs, chunksize=1)
    tot = {}
    for k, d, a, b in R:
        if k == "JS":
            ok = a == b
            note = f"信号 实盘 {len(a)} 回测 {len(b)}，只在实盘 {sorted(a - b)}，只在回测 {sorted(b - a)}"
        elif k == "ML":
            ok = a[0] == b[0]
            print(f"  机器 {d:%Y-%m-%d} 前 10 名共同 {len(set(a[0][:10]) & set(b[0][:10]))}，前 30 名共同 {len(set(a[0]) & set(b[0]))}；股票池 {a[1]} / {b[1]} 只；指标平均差 {b[2]:.4f}，差最多的 {b[3]}；市净率中位数 {a[2]:.3f}")
            note = ""
        elif k == "AN":
            ok = a == b
            note = f"前 3 名{'一样' if a[:3] == b[:3] else f' 实盘 {a[:3]} 回测 {b[:3]}'}，前 9 名共同 {len(set(a) & set(b))}"
        elif k == "SP":
            ok = a[:20] == b[:20]
            note = f"前 20 名共同 {len(set(a[:20]) & set(b[:20]))}，前 60 名共同 {len(set(a) & set(b))}"
        else:
            ok = a[0] == b[0] and (not a[0] or a[1] == b[1])
            note = f"出信号 {a[0]} / {b[0]}" + (f"，买的 5 只共同 {len(set(a[1]) & set(b[1]))}，前 20 名共同 {len(set(a[2]) & set(b[2]))}" if b[0] else "")
        tot.setdefault(k, []).append(ok)
        if not ok:
            print(f"  ✗ {k} {d:%Y-%m-%d} {note}")
    print("；".join(f"{k} {sum(v)}/{len(v)} 天完全一样" for k, v in tot.items()), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    prep() if sys.argv[1] == "prep" else run(*(int(x) for x in sys.argv[2:4]), *sys.argv[4:5])
