"""标准 A / B / C：减去现有条件、加上其他数据、多种搭配的测试。

    python scripts/abc_mix.py prep            # 整理全部条件（需要 flow_test.py prep 的缓存），存到 COMBO_CACHE/abc_mix.pkl
    python scripts/abc_mix.py single          # 第一步：单项加减 + 随机对照
    python scripts/abc_mix.py combo           # 第二步：有效项的 2~4 项搭配
    python scripts/abc_mix.py final           # 第三步：胜出搭配复查（200 次、逐年、换参数）
账户口径同纸上交易：5 只，信号里随机挑，涨 20% 或满 60 个交易日卖，已扣成本。
所有数据都按当时能看到的算：财报按法定截止日，ETF 份额和融资余额用前一天的。
训练期 2017–2022，验证期 2023 至今。结果汇总见 reports/abc_mix.md。
"""
from __future__ import annotations

import itertools
import json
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
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import small_account as sa  # noqa: E402
from anchor_vs_js import stats  # noqa: E402
from screener import store, strategy  # noqa: E402

BASE = Path(os.environ.get("COMBO_CACHE", tempfile.gettempdir()))
CACHE = BASE / "abc_mix.pkl"
np.seterr(all="ignore")
K = {}


def prep():
    import abc_optimize as ao
    import backtest as bt
    from screener import fundpanel, sources
    from screener import indicators as ind
    t0 = time.time()
    from legacy_abc import legacy
    cfg = legacy(yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")))
    ctx = bt.prepare(cfg, ao.START)
    w, fund, dates, codes = ctx["w"], ctx["fund"], ctx["dates"], list(ctx["codes"])
    res = strategy.compute(w, names=ctx["names"], factor=ctx["factor"], idx_close=ctx["idx_close"], cfg=cfg, ind_rank=ctx["ind_rank"], rs_rank=ctx["rsr"], fund=fund)
    names = pd.Series(ctx["names"])
    c, h, l, v = w["close"], w["high"], w["low"], w["volume"]
    cf = c.ffill()
    B = lambda x: x.fillna(False).values.astype(bool)  # noqa: E731
    F32 = lambda x: x.values.astype(np.float32)  # noqa: E731
    lim = np.array([sources.limit_pct(x, names.get(x, "")) for x in codes])
    out = dict(dates=dates, codes=codes, O=w["open"].values, C=cf.values, H=h.values, lim=lim, bc=cfg["backtest"], start_i=int(dates.searchsorted(ao.START)))
    out["comp"] = {k: ao.components(k, w, res, cfg, codes)[0] for k in "ABC"}
    out["filt"] = B(res["filt"])
    for k in "ABC":
        m = out["filt"].copy()
        for x in out["comp"][k].values():
            m &= x
        assert (m == B(res[f"buy_{k}"])).all(), k
    U = pd.DataFrame(out["filt"], index=dates, columns=codes)
    rr = c / ind.prev_valid(c) - 1
    qfq = c / ctx["factor"].reindex(codes).values
    fmv = fund["float_mv"]
    sh = store.read_meta("shares").set_index("code")
    tmv = fmv * (sh["total_shares"] / sh["float_shares"]).reindex(codes).values
    fin = fundpanel._read("fin_q").sort_values(["code", "period"]).copy()
    g = fin.groupby("code")
    fin["ttm"] = g["np_q"].rolling(4).sum().values
    fin["dyoy"] = fin["dedt_q"] - g["dedt_q"].shift(4)
    fin["ryoy"] = fin["rev_q"] / g["rev_q"].shift(4) - 1
    fin["avail"] = fin["period"].map(fundpanel.avail_date)
    aw = lambda col: fundpanel._asof_wide(fin.dropna(subset=[col]), col, dates, codes)  # noqa: E731
    ttm, dyoy, ryoy, eq = aw("ttm"), aw("dyoy"), aw("ryoy"), aw("equity")
    raw = {   # 连续值，越大越靠后；百分位在基础过滤后的股票里排
        "波动": rr.rolling(20, min_periods=15).std(), "换手": (v * 100 * qfq / fmv).rolling(20, min_periods=10).mean(),
        "PB": tmv / eq.where(eq > 0), "市值": fmv, "20日涨幅": cf / cf.shift(20) - 1, "60日涨幅": cf / cf.shift(60) - 1, "120日强度": ctx["rsr"].reindex(index=dates, columns=codes)}
    pct = {k: x.where(U).rank(axis=1, pct=True) for k, x in raw.items()}
    pe = tmv / ttm.where(ttm > 0)
    comp3 = ((pct["波动"] + pct["换手"] + pct["PB"]) / 3).rank(axis=1, pct=True)
    zt = B(c >= ind.prev_valid(c) * (1 + lim[None, :] - 0.003))
    zt5 = pd.DataFrame(zt).rolling(5, min_periods=1).max().values.astype(bool)
    A = {}
    for n in (.3, .5, .7):
        t = f"{n:.0%}"
        A[f"低波动 {t}"], A[f"低换手 {t}"], A[f"低 PB {t}"] = B(pct["波动"] <= n), B(pct["换手"] <= n), B(pct["PB"] <= n)
        A[f"三因子综合前 {t}"] = B(comp3 <= n)
    A["高波动 50%"], A["高换手 50%"] = B(pct["波动"] > .5), B(pct["换手"] > .5)
    A["流通市值 < 50 亿"], A["流通市值 > 50 亿"], A["流通市值 > 100 亿"], A["流通市值 > 300 亿"] = B(fmv < 5e9), B(fmv > 5e9), B(fmv > 1e10), B(fmv > 3e10)
    A["近 4 季盈利"], A["不连亏 2 季"] = B(ttm > 0), B(~(fund["loss_streak"] >= 2))
    A["扣非同比增长"], A["营收同比增长"], A["营收增长 > 20%"] = B(dyoy > 0), B(ryoy > 0), B(ryoy > .2)
    A["市盈率 0~30"], A["市盈率 0~20"] = B(pe <= 30), B(pe <= 20)
    A["商誉 / 净资产 < 30%"] = B(~(fund["gw_ratio"] > .3))
    A["120 日强度前 50%"], A["120 日强度前 20%"], A["120 日强度后 50%"] = B(raw["120日强度"] >= .5), B(raw["120日强度"] >= .8), B(raw["120日强度"] < .5)
    A["跑赢大盘（20 日）"] = B(res["rs_ok"])
    A["20 日涨幅不在前 20%"], A["60 日涨幅在后 50%"] = B(pct["20日涨幅"] <= .8), B(pct["60日涨幅"] <= .5)
    A["近 5 天没有涨停"] = ~zt5
    A["日 RSI < 65"] = B(res["rsi"] < 65)
    A["周 RSI < 65"] = B(res["wrsi"] < 65)
    A["不含创业板"] = np.repeat(np.array([[not x.startswith(("sz300", "sz301"))] for x in codes]).T, len(dates), 0)
    A["不含创业板和科创板"] = np.repeat(np.array([[not x.startswith(("sz300", "sz301", "sh688", "sh689"))] for x in codes]).T, len(dates), 0)
    FC = pd.read_pickle(BASE / "flow_cache.pkl")
    assert (FC["M"].index == dates).all() and FC["BIG"].shape[1] == len(codes)
    big = pd.DataFrame(FC["BIG"]).rolling(3, min_periods=1).sum().values
    A["主力资金 3 日净流入"], A["主力资金 3 日净流出"] = big > 0, big < 0
    mr = pd.DataFrame(FC["MR"])
    A["融资余额 5 日没减少（只有沪市数据）"] = ~((mr / mr.shift(5) - 1).shift(1).values < 0)
    # 市场级（一维）
    M, MK = FC["M"], {}
    nz = lambda s: s.reindex(dates).fillna(False).values.astype(bool)  # noqa: E731
    ma20 = cf.rolling(20, min_periods=20).mean()
    brd = ((cf > ma20) & U).sum(axis=1) / U.sum(axis=1)
    dt = (c <= ind.prev_valid(c) * (1 - lim[None, :] + .003)).where(U, False).sum(axis=1)
    MK["站上 20 日线的股票 > 50%"], MK["站上 20 日线的股票 < 50%"] = nz(brd > .5), nz(brd < .5)
    MK["近 5 天跌停合计 < 50 家"] = nz(dt.rolling(5).sum() < 50)
    MK["ETF 5 日净申购 > 0"], MK["ETF 5 日净赎回"] = nz(M["ETF净申购"].rolling(5).sum().shift(1) > 0), nz(M["ETF净申购"].rolling(5).sum().shift(1) < 0)
    MK["全市场融资余额 5 日增加"] = nz((M["融资余额"] / M["融资余额"].shift(5) - 1).shift(1) > 0)
    amt = M["全市场成交额"]
    MK["全市场成交额放大（5 日 > 20 日）"] = nz(amt.rolling(5).mean() > amt.rolling(20).mean())
    ix = ctx["idx_close"].reindex(dates).ffill()
    MK["沪深300 近 20 日上涨"] = nz(ix > ix.shift(20))
    z = store.read_meta("index_csi1000").set_index("date")["close"].astype(float)
    z.index = pd.to_datetime(z.index)
    MK["中证1000 在 20 周线上"] = nz(strategy.market_state(z.reindex(dates).ffill(), 20)["ok"])
    out["mkt"] = {n: nz(strategy.market_state(ctx["idx_close"], n)["ok"].reindex(dates).ffill()) for n in (15, 20, 25)}
    out["ir"] = F32(ctx["ind_rank"].reindex(index=dates, columns=codes))
    # 当天信号里"优先买哪几只"
    R = {"波动小": raw["波动"], "换手低": raw["换手"], "PB 低": raw["PB"], "市值小": fmv, "市值大": -fmv, "120 日最强": -raw["120日强度"], "120 日最弱": raw["120日强度"],
         "日 RSI 低": res["rsi"], "20 日涨幅小": raw["20日涨幅"], "行业最强": -ctx["ind_rank"].reindex(index=dates, columns=codes), "总分高（现在的排法）": -(res["score"] * 1000 - res["rsi"])}
    out["add"], out["mk"], out["key"] = A, MK, {k: F32(x) for k, x in R.items()}
    pd.to_pickle(out, CACHE, protocol=4)
    print(f"单股条件 {len(A)}，市场条件 {len(MK)}，排序 {len(R)}  {time.time() - t0:.0f}s  {CACHE.stat().st_size / 1e9:.1f}GB")


ENV0 = {"A": ("大盘", "板块0.5"), "B": ("大盘", "板块0.67"), "C": ("大盘",)}


def mask(which, ch=()):
    """ch：对现行规则的改动，('-', 条件) 去掉；('+', 条件) 加上；('大盘', n) 换均线；('板块', x) 换门槛；('排', 键, 前几)；('随机', 种子)。"""
    drop = {x[1] for x in ch if x[0] == "-"}
    n, sec = 20, {"A": .5, "B": .67, "C": None}[which]
    for x in ch:
        n = x[1] if x[0] == "大盘" else n
        sec = x[1] if x[0] == "板块" else sec
    S = K["filt"].copy()
    for k, m in K["comp"][which].items():
        if k not in drop:
            S &= m
    if "大盘强势" not in drop:
        S &= K["mkt"][n][:, None]
    if sec and "板块强势" not in drop:
        S &= np.nan_to_num(K["ir"], nan=-1) >= sec
    for x in ch:
        if x[0] == "+":
            S &= K["add"][x[1]] if x[1] in K["add"] else K["mk"][x[1]][:, None]
        elif x[0] == "随机":
            rng = np.random.default_rng(1000 + x[1])
            q = (K["dates"].year * 4 + K["dates"].quarter).values
            keep = rng.random((q.max() - q.min() + 1, S.shape[1])) < .5
            S &= keep[q - q.min()]
    for x in ch:
        if x[0] == "排":
            R = np.where(S, K["key"][x[1]], np.nan)
            r = pd.DataFrame(R).rank(axis=1, method="first").values
            S &= r <= x[2]
    S[:K["start_i"]] = False
    return S


def label(ch):
    f = {"-": lambda x: f"去掉「{x[1]}」", "+": lambda x: f"加「{x[1]}」", "大盘": lambda x: f"大盘改 {x[1]} 周", "板块": lambda x: f"板块门槛 {x[1]}",
         "排": lambda x: f"优先{x[1]}（前 {x[2]}）", "随机": lambda x: f"随机筛掉一半 #{x[1]}"}
    return " + ".join(f[x[0]](x) for x in ch) or "现行规则"


def run(a):
    which, ch, seeds = a
    sa.G.update({k: K[k] for k in ("O", "C", "H", "lim", "bc", "start_i")}, is_last=None, rank_n=None)
    S = mask(which, ch)
    sa.G["S"] = S
    d = K["dates"][K["start_i"]:]
    cv = [pd.Series(sa.run_one(("S", 5, i))[0], index=d) for i in range(*seeds)]
    q = pd.DataFrame([stats(x) for x in cv])
    z = q.median()
    y = pd.DataFrame([sa.yearly(x.values, d) for x in cv]).median()
    return dict(which=which, ch=ch, n=S.sum() / 9.97, cagr=z.cagr, train=z.train, valid=z.valid, mdd=z.mdd, lo=q.cagr.quantile(.25), hi=q.cagr.quantile(.75), year=y.round(3).to_dict())


def show(r, base=None):
    d = f"（{r['cagr'] - base['cagr']:+.1%}）" if base else ""
    return f"{label(r['ch'])} | 年{r['n']:.0f} | 全{r['cagr']:+.1%}{d} 训{r['train']:+.1%} 验{r['valid']:+.1%} 回撤{r['mdd']:.0%}"


def go(jobs):
    with mp.get_context("fork").Pool(4) as p:
        return p.map(run, jobs, chunksize=1)


def singles(which):
    J = [()] + [(("-", k),) for k in K["comp"][which]] + [(("-", "大盘强势"),)] + ([(("-", "板块强势"),)] if which != "C" else [])
    J += [(("+", k),) for k in list(K["add"]) + list(K["mk"])]
    J += [(("排", k, 10),) for k in K["key"]]
    return J


# 第二步用的候选：单项里两段都不差、或者方向合理的
POOL = {
    "A": [("-", "60日线上方"), ("-", "量比>1.2"), ("+", "低换手 70%"), ("+", "低换手 50%"), ("+", "低波动 30%"), ("+", "低波动 50%"), ("+", "三因子综合前 50%"), ("+", "60 日涨幅在后 50%"),
          ("+", "营收增长 > 20%"), ("+", "低 PB 70%"), ("排", "波动小", 10), ("排", "换手低", 10), ("排", "市值大", 10)],
    "B": [("-", "近期超卖或底背离"), ("-", "MACD柱拐头"), ("-", "收阳"), ("+", "ETF 5 日净赎回"), ("+", "沪深300 近 20 日上涨"), ("+", "跑赢大盘（20 日）"), ("+", "低换手 70%"), ("+", "低波动 50%"),
          ("排", "行业最强", 10), ("排", "换手低", 10), ("排", "PB 低", 10)],
    "C": [("-", "突破箱体上沿"), ("+", "低换手 50%"), ("+", "低 PB 30%"), ("+", "三因子综合前 30%"), ("+", "周 RSI < 65"), ("+", "日 RSI < 65"), ("+", "沪深300 近 20 日上涨"), ("+", "营收同比增长"),
          ("+", "ETF 5 日净赎回"), ("排", "市值小", 10), ("排", "日 RSI 低", 10), ("排", "换手低", 10)],
}


D_ = lambda *x: tuple(("-", i) for i in x)  # noqa: E731
P_ = lambda *x: tuple(("+", i) for i in x)  # noqa: E731
_a1, _a2 = D_("60日线上方") + P_("低波动 50%", "营收增长 > 20%"), P_("低换手 70%", "低 PB 70%")
_b1, _c1, _c2 = D_("近期超卖或底背离", "MACD柱拐头"), D_("突破箱体上沿") + P_("低换手 50%"), P_("三因子综合前 30%", "周 RSI < 65")
_env = lambda c, s: [c + (("大盘", 15),), c + (("大盘", 25),)] + [c + (("板块", x),) for x in s]  # noqa: E731
FINAL = {   # 名称 -> (改动, 换参数的邻居)
    "A": {"A1": (_a1, [D_("60日线上方") + P_("低波动 30%", "营收增长 > 20%"), D_("60日线上方") + P_("低波动 70%", "营收增长 > 20%"), D_("60日线上方") + P_("低波动 50%", "营收同比增长"), D_("60日线上方") + P_("低波动 50%"),
                       P_("低波动 50%", "营收增长 > 20%")] + _env(_a1, (.4, .67))),
          "A2": (_a2 + (("排", "波动小", 10),), [_a2 + (("排", "波动小", k),) for k in (5, 20)] + [P_("低换手 50%", "低 PB 70%") + (("排", "波动小", 10),), P_("低换手 70%", "低 PB 50%") + (("排", "波动小", 10),),
                                            P_("低换手 70%") + (("排", "波动小", 10),)] + _env(_a2 + (("排", "波动小", 10),), (.4, .67)))},
    "B": {"B1": (_b1 + (("排", "换手低", 10),), [_b1 + (("排", "换手低", k),) for k in (5, 20)] + [_b1, _b1 + P_("低换手 70%"), _b1 + P_("低换手 50%"), _b1 + (("排", "波动小", 10),)] + _env(_b1 + (("排", "换手低", 10),), (.5, .8))),
          "B2": (D_("近期超卖或底背离") + (("排", "换手低", 10),), [D_("近期超卖或底背离") + (("排", "换手低", 5),), D_("近期超卖或底背离") + P_("低换手 50%")])},
    "C": {"C1": (_c1 + (("排", "市值小", 10),), [_c1 + (("排", "市值小", k),) for k in (5, 20)] + [_c1, D_("突破箱体上沿") + P_("低换手 70%") + (("排", "市值小", 10),), D_("突破箱体上沿") + P_("低换手 30%") + (("排", "市值小", 10),)]
                 + _env(_c1 + (("排", "市值小", 10),), (.5,))),
          "C2": (_c2, [P_("三因子综合前 30%", "日 RSI < 65"), P_("三因子综合前 50%", "周 RSI < 65"), P_("三因子综合前 30%")] + _env(_c2, (.5,)))},
}


def main():
    cmd = sys.argv[1]
    if cmd == "prep":
        return prep()
    t0 = time.time()
    K.update(pd.read_pickle(CACHE))
    if cmd == "single":
        J = [(w, ch, (0, 40)) for w in "ABC" for ch in singles(w) + [(("随机", i),) for i in range(16)]]
        R = go(J)
        pd.to_pickle(R, BASE / "abc_single.pkl")
        for w in "ABC":
            X = [r for r in R if r["which"] == w]
            b = X[0]
            print(f"\n## {w}  {show(b)}")
            rd = np.array([[r["cagr"], r["train"], r["valid"]] for r in X if r["ch"] and r["ch"][0][0] == "随机"])
            print(f"随机对照 16 次：年化中位 {np.median(rd[:, 0]):+.1%}，标准差 {rd[:, 0].std():.1%}，最好 {rd[:, 0].max():+.1%}，最差 {rd[:, 0].min():+.1%}")
            for r in sorted((r for r in X[1:] if r["ch"][0][0] != "随机"), key=lambda r: -r["cagr"]):
                print(("★ " if r["train"] > b["train"] and r["valid"] > b["valid"] else "  ") + show(r, b))
    if cmd == "combo":
        w = sys.argv[2]
        S1 = {r["ch"]: r for r in pd.read_pickle(BASE / "abc_single.pkl") if r["which"] == w}
        fam = lambda x: x[0] if x[0] == "排" else x[1].split(" ")[0]  # noqa: E731    同一类只取一个
        ok = lambda c: len({fam(x) for x in c}) == len(c)  # noqa: E731
        C2 = [c for n in (2, 3) for c in itertools.combinations(POOL[w], n) if ok(c)]
        R = go([(w, c, (0, 24)) for c in C2])
        top = sorted((r for r in R if len(r["ch"]) == 3), key=lambda r: -min(r["train"], r["valid"]) - r["cagr"])[:8]
        C4 = {tuple(sorted(r["ch"] + (x,), key=POOL[w].index)) for r in top for x in POOL[w] if ok(r["ch"] + (x,))}
        R += go([(w, c, (0, 24)) for c in C4])
        pd.to_pickle(R, BASE / f"abc_combo_{w}.pkl")
        b = S1[()]
        print(f"## {w}  {show(b)}；搭配 {len(R)} 组，年化中位 {np.median([r['cagr'] for r in R]):+.1%}，超过现行规则的 {np.mean([r['cagr'] > b['cagr'] for r in R]):.0%}")
        for r in sorted(R, key=lambda r: -r["cagr"])[:14]:
            print(("★ " if r["train"] > b["train"] and r["valid"] > b["valid"] else "  ") + show(r, b))
        print("每一项出现时的平均年化：" + "；".join(f"{label((x,))} {np.mean([r['cagr'] for r in R if x in r['ch']]):+.1%}" for x in POOL[w]))
    if cmd == "final":
        J, tag = [], []
        for w, L in FINAL.items():
            for name, (ch, nb) in {"现行规则": ((), []), **L}.items():
                J += [(w, ch, (1000, 1200))] + [(w, x, (0, 40)) for x in nb]
                tag += [(name, 0)] + [(name, 1)] * len(nb)
        for (name, k), r in zip(tag, go(J)):
            if k == 0:
                S = mask(r["which"], r["ch"])
                sh = (S & K["add"]["三因子综合前 30%"]).sum() / S.sum()
                print(f"\n[{r['which']}] {name}：{show(r)}（25~75% 分位 {r['lo']:+.1%}~{r['hi']:+.1%}）冷清便宜股占 {sh:.0%}\n   逐年 " + " ".join(f"{str(y)[2:]}:{v:+.0%}" for y, v in r["year"].items()))
            else:
                print("     换参数：" + show(r))
    if cmd == "walk":
        for w in "ABC":
            R = [r for r in pd.read_pickle(BASE / "abc_single.pkl") if r["which"] == w and not (r["ch"] and r["ch"][0][0] == "随机")]
            b = R[0]
            R += pd.read_pickle(BASE / f"abc_combo_{w}.pkl")
            Y = pd.DataFrame([r["year"] for r in R])
            L1 = np.log1p(Y)
            res = {k: [] for k in ("第一名", "前 10 名平均", "现行规则", "全部搭配平均")}
            pick = []
            ys = [y for y in Y.columns if y >= 2020]
            for y in ys:
                past = L1[[c for c in Y.columns if c < y]].mean(axis=1)
                o = past.sort_values(ascending=False).index
                res["第一名"].append(Y.at[o[0], y])
                res["前 10 名平均"].append(Y.loc[o[:10], y].mean())
                res["现行规则"].append(b["year"][y])
                res["全部搭配平均"].append(Y[y].mean())
                pick.append(f"{y}：{label(R[o[0]]['ch'])}")
            print(f"\n## {w} 逐年滚动（{len(R)} 组里只用之前年份挑）")
            for k, v in res.items():
                print(f"{k}：年化 {np.exp(np.log1p(v).mean()) - 1:+.1%} | " + " ".join(f"{str(y)[2:]}:{x:+.0%}" for y, x in zip(ys, v)))
            print("每年挑中：" + "；".join(pick))
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
