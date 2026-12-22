"""恐慌日买"业绩改善 + 前期跌得多"的股票（独立于净水回踩的池子）：小账户与稳健性核对。

由 scripts/combo_search.py panic 选出。规则：
  时机：股票池跌停 ≥ 50 家，第二天开盘买，拿 10 个交易日收盘卖；平时空仓
  池子：非 ST、上市满 120 天、20 日均成交额 ≥ 3000 万、流通市值 ≥ 20 亿、不含创业板、不含净水回踩因子池
  去蓝筹：流通市值 < 500 亿，不含银行 / 煤炭 / 公用事业 / 交通运输 / 石油石化
  排雷（热度）：近 5 天有涨停、近 20 天有跌停、20 日波动 / 单日最大涨幅 / 换手 各最高 20% 的剔除
  排雷（亏损）：连续 ≥ 2 季扣非亏损、近 4 季净利润合计亏损的剔除（2026-12-22 加入：不加时名单里常有长期亏损、只是亏得少了的公司）
  打分：扣非同比增量 ÷ 市值（越大越好）+ 20 日跌幅 + 60 日跌幅，三项百分位等权，取前 20 名，账户随机拿其中 5 只

    python scripts/panic_value.py
结果：reports/panic_value.md
"""
from __future__ import annotations

import inspect
import multiprocessing as mp
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import panic  # noqa: E402
import small_account as sa  # noqa: E402
from anchor_vs_js import mix, stats  # noqa: E402
from screener import fundpanel, store  # noqa: E402

np.seterr(all="ignore")
P, Q, G, RUNS, HOLD, TOP = panic.P, panic.Q, panic.G, 200, 10, 20


def main():
    tt = time.time()
    # 复用 panic.main 的数据准备部分（跌停家数、成交规则完全一致）
    exec(textwrap.dedent(inspect.getsource(panic.main).split("\n", 1)[1]).split("# ---- 1.")[0], panic.__dict__)
    g = panic.__dict__
    D, dates, codes, n, s0, sp, sd, c = (g[k] for k in ("D", "dates", "codes", "n", "s0", "sp", "sd", "c"))
    C, O, LIM, T, r, ndt, qfq = G["C"], G["O"], G["LIM"], G["T"], pd.DataFrame(g["r"]), g["ndt"], g["qfq"]
    cy, v = g["cy"], g["v"]
    fmv, amt = g["fmv"].ffill().values, g["amt"].values
    Ub = (c.notna().cumsum().values > 120) & c.notna().values & (amt >= 3e7) & (fmv >= 2e9) & ~cy[None] & ~D["pool"]
    U = Ub & g["not_st"][None]
    ind = store.read_meta("industry").drop_duplicates("code").set_index("code").industry.reindex(codes).fillna("?").values
    blue = (fmv >= 5e10) | np.isin(ind, ["银行", "煤炭", "公用事业", "交通运输", "石油石化"])[None]
    fin = fundpanel._read("fin_q").sort_values(["code", "period"]).copy()
    fin["avail"] = fin.period.map(fundpanel.avail_date)
    fin["yoy"] = fin.dedt_q - fin.groupby("code").dedt_q.shift(4)
    fin["ttm"] = fin.groupby("code").np_q.rolling(4).sum().values
    ttm = fundpanel._asof_wide(fin.dropna(subset=["ttm"]), "ttm", dates, codes).values
    lossy = (D["fund"]["loss_streak"].values >= 2) | ~(ttm > 0)
    yoy = fundpanel._asof_wide(fin.dropna(subset=["yoy"]), "yoy", dates, codes).values
    tmv = (qfq.ffill() * store.read_meta("shares").set_index("code").total_shares.reindex(codes).values).values
    sh = lambda k: C / np.vstack([np.full((k, C.shape[1]), np.nan), C[:-k]]) - 1  # noqa: E731
    d20, d60, imp = sh(20), sh(60), yoy / tmv
    turn = pd.DataFrame((v * 100 * qfq).values / fmv)
    zt5 = pd.DataFrame(G["LIM"] * 0 + (r.values >= LIM - .003)).rolling(5, min_periods=1).max().values > 0
    dt20 = pd.DataFrame((r.values <= -LIM + .003).astype(float)).rolling(20, min_periods=1).max().values > 0
    heat = [r.rolling(20, min_periods=15).std().values, r.rolling(20, min_periods=15).max().values, turn.rolling(20, min_periods=10).mean().values]
    print(f"指标 {time.time() - tt:.0f}s", flush=True)

    def rank(a, u):
        x = np.where(u, a, np.nan)
        k = np.isfinite(x)
        o = np.argsort(np.argsort(np.where(k, x, np.inf), 1), 1) + 1.0
        z = o / np.maximum(k.sum(1, keepdims=True), 1)
        return np.where(k, z, np.where(u, 0.5, np.nan))

    def build(base, fs, mine=True, noblue=True, top=TOP, loss=True):
        u = base.copy()
        if loss:
            u &= ~lossy
        if mine:
            u &= ~zt5 & ~dt20
            for h in heat:
                u &= ~(rank(h, base) > 0.8)
        if noblue:
            u &= ~blue
        if not fs:
            return u
        s = sum((rank(a, base) if w > 0 else 1 - rank(a, base)) for a, w in fs)
        s = np.where(u, s, -np.inf)
        th = -np.partition(-s, top - 1, axis=1)[:, top - 1:top]
        return u & (s >= th)
    main_f = [(imp, 1), (d20, -1), (d60, -1)]
    pools = {"main": build(U, main_f), "nomine": build(U, main_f, False), "blue": build(U, main_f, True, False),
             "imp": build(U, main_f[:1]), "drop": build(U, main_f[1:]), "none": build(U, None),
             "size": build(U, [(imp, 1), (fmv, -1)], False), "st": build(Ub, main_f), "top10": build(U, main_f, top=10),
             "top40": build(U, main_f, top=40), "lossy": build(U, main_f, loss=False)}
    # 网页 / 纸上交易的挑法：前 20 名里按名次每个行业取一只，取前 5 只
    sc = sum((rank(a, U) if w_ > 0 else 1 - rank(a, U)) for a, w_ in main_f)
    pools["live"] = np.zeros_like(U)
    for t in panic.ep_dates(G["sig"], s0, n, HOLD):
        j = np.flatnonzero(pools["main"][t])
        j = j[np.argsort(-sc[t, j], kind="stable")][:TOP]
        first = list(pd.Series(j).groupby(ind[j], sort=False).first())
        pools["live"][t, (first + [x for x in j if x not in first])[:5]] = True
    G["pools"].update(pools)
    ts = np.array(panic.ep_dates(G["sig"], s0, n, HOLD))
    tr = ts < sp
    L = ["# 恐慌日买\"业绩改善 + 前期跌得多\"", "", f"区间 {sd[0].date()} ~ {sd[-1].date()}，训练期 2017–2022，验证期 2023 至今，恐慌 {tr.sum()} + {(~tr).sum()} 次。", "",
         *__doc__.split("\n")[2:10], "", "## 一、选股有没有用（整篮子等权，每次平均，已扣 0.3%）", "",
         "| 池子 | 训练期 | 赚钱次数 | 验证期 | 赚钱次数 | 最差 | 去掉最好一次（训 / 验） |", "| --- | --- | --- | --- | --- | --- | --- |"]
    lab = {"none": "不排序，整个池子", "main": "**主方案：业绩改善 + 20/60 日跌幅**", "imp": "只看业绩改善", "drop": "只看跌幅", "nomine": "主方案，不排热度雷", "lossy": "主方案，不限制亏损", "live": "网页的挑法：每行业取一只，前 5 只",
           "blue": "主方案，含蓝筹", "top10": "主方案，取前 10", "top40": "主方案，取前 40", "size": "业绩改善 + 小市值，不排雷",
           "st": "主方案，把现在的 ST 股也放回去", "low": "净水回踩因子池（对照）"}
    B = {}
    for k, nme in lab.items():
        b = B[k] = panic.basket(ts, G["pools"][k], HOLD)
        L.append(f"| {nme} | {P(b[tr].mean(), 2)} | {Q((b[tr] > 0).mean())} | {P(b[~tr].mean(), 2)} | {Q((b[~tr] > 0).mean())} | {P(b.min())} "
                 f"| {P(np.sort(b[tr])[:-1].mean(), 2)} / {P(np.sort(b[~tr])[:-1].mean(), 2)} |")
    rng = np.random.default_rng(3)
    allt = np.arange(s0, n - HOLD - 1)
    full = np.full(n, np.nan)
    full[allt] = panic.basket(allt, pools["main"], HOLD)
    yr = dates.year.values
    cnt = pd.Series(yr[ts]).value_counts()
    pl = np.empty((3000, 2))
    for i in range(3000):
        pk = np.concatenate([rng.choice(allt[yr[allt] == y], size=q, replace=False) for y, q in cnt.items()])
        pl[i] = np.nanmean(full[pk[pk < sp]]), np.nanmean(full[pk[pk >= sp]])
    m = B["main"]
    boot = lambda x: np.percentile(rng.choice(x, (5000, len(x))).mean(1), [2.5, 97.5])  # noqa: E731
    L += ["", "随机日子对照（同样选股，每年随机挑同样多的日子，3000 次）：", ""]
    for i, (s, q) in enumerate((("训练期", tr), ("验证期", ~tr))):
        lo, hi = boot(m[q])
        e = m[q] - B["none"][q]
        L.append(f"- {s}：恐慌日 {P(m[q].mean(), 2)}（95% 区间 {P(lo, 2)} ~ {P(hi, 2)}），随机日子 {P(pl[:, i].mean(), 2)}，好过 {Q((pl[:, i] < m[q].mean()).mean())} 的随机结果；"
                 f"比整个池子多 {P(e.mean(), 2)}（t={e.mean() / e.std(ddof=1) * len(e) ** .5:.1f}）")
    L += ["", "换门槛、换持有天数（主方案，每次平均）", "", "| 门槛 | 持有 | 训练 次数 / 平均 | 验证 次数 / 平均 |", "| --- | --- | --- | --- |"]
    for th, h in [(30, 10), (50, 10), (80, 10), (100, 10), (150, 10), (50, 3), (50, 5), (50, 15), (50, 20)]:
        q = np.array(panic.ep_dates(ndt >= th, s0, n, h))
        x = panic.basket(q, pools["main"], h)
        L.append(f"| ≥{th} 家 | {h} 天 | {(q < sp).sum()} / {P(x[q < sp].mean(), 2)} | {(q >= sp).sum()} / {P(x[q >= sp].mean(), 2)} |")
    print(f"篮子 {time.time() - tt:.0f}s", flush=True)

    V = {"主方案，5 只，拿 10 天": ("main", 10, None, None, "one"), "主方案，拿 5 天": ("main", 5, None, None, "one"),
         "主方案，拿 20 天": ("main", 20, None, None, "one"), "主方案，止损 5% 止盈 10%": ("main", 10, .05, .10, "one"),
         "主方案，止损 8% 止盈 16%，最多 20 天": ("main", 20, .08, .16, "one"), "主方案，只止盈 10%": ("main", 10, None, .10, "one"),
         "网页的挑法（固定 5 只，只有一条路径）": ("live", 10, None, None, "one"), "主方案，不限制亏损": ("lossy", 10, None, None, "one"),
         "主方案，不排热度雷": ("nomine", 10, None, None, "one"), "业绩改善 + 小市值，不排雷": ("size", 10, None, None, "one"),
         "不排序，整个池子随机": ("none", 10, None, None, "one"), "净水因子池随机（上次的基准）": ("low", 10, None, None, "one")}
    L += ["", f"## 二、5 只小账户（随机挑股 {RUNS} 次，中位；括号是差运气 10%）", "",
          "| 做法 | 训练年化 | 验证年化 | 全程年化 | 最大回撤 | 赚钱次数（训 / 验） | 盈亏比 | 单笔胜率 | 单笔亏超 15% |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    keep = {}
    with mp.get_context("fork").Pool(4) as pool:
        for nme, a in V.items():
            rs = pool.map(panic.account, [(*a, s) for s in range(RUNS)], chunksize=10)
            es = [pd.Series(x[0], index=sd) for x in rs]
            keep[nme] = es
            S = pd.DataFrame([stats(e) for e in es])
            x = np.array([(t, z) for q in rs for t, z in q[1]])
            lg = np.array([z for q in rs for _, z in q[2]])
            w = x[:, 1] > 0
            L.append(f"| {nme} | {P(S.train.median())} | {P(S.valid.median())} | **{P(S.cagr.median())}**（{P(S.cagr.quantile(.1))}） | {P(S.mdd.median())} "
                     f"| {Q(w[x[:, 0] < sp].mean())} / {Q(w[x[:, 0] >= sp].mean())} | {x[w, 1].mean() / -x[~w, 1].mean():.2f} | {Q((lg > 0).mean())} | {(lg < -.15).mean():.1%} |")
        js = [pd.Series(x[0], index=sd) for x in pool.map(sa.run_one, [("a2", 5, s) for s in range(RUNS)], chunksize=10)]
    base = keep["主方案，5 只，拿 10 天"]
    flat = pd.Series(1.0, index=sd)
    L += ["", "## 三、和净水回踩的关系", "", f"日收益相关性（中位）：{np.median([a.pct_change().corr(b.pct_change()) for a, b in zip(js, base)]):.2f}", "",
          "| 组合（资金分开，每月再平衡） | 训练年化 | 验证年化 | 全程年化 | 最大回撤 | 夏普 |", "| --- | --- | --- | --- | --- | --- |"]
    for nme, es in {"净水回踩 100%": js, "新策略 100%": base, "净水 80% + 新策略 20%": [mix(a, b, .8) for a, b in zip(js, base)],
                    "净水 60% + 新策略 40%": [mix(a, b, .6) for a, b in zip(js, base)], "净水 50% + 新策略 50%": [mix(a, b, .5) for a, b in zip(js, base)],
                    "净水 60% + 现金 40%": [mix(a, flat, .6) for a in js]}.items():
        S = pd.DataFrame([stats(e) for e in es]).median()
        L.append(f"| {nme} | {P(S.train)} | {P(S.valid)} | **{P(S.cagr)}** | {P(S.mdd)} | {S.sharpe:.2f} |")
    L += ["", "## 四、每年（整篮子，每次平均 × 次数）", "", "| 年份 | 恐慌次数 | 主方案 | 整个池子 | 净水因子池 |", "| --- | --- | --- | --- | --- |"]
    for y in sorted(set(yr[ts])):
        q = yr[ts] == y
        L.append(f"| {y} | {q.sum()} | {P(m[q].mean(), 2)} | {P(B['none'][q].mean(), 2)} | {P(B['low'][q].mean(), 2)} |")
    L += ["", "## 局限", "", f"- 只有 {len(ts)} 次恐慌；主方案是从约 3760 种组合里按训练期挑出来的，会偏乐观。",
          "- 不含已退市股；流通股本、行业用现在的数值近似；财报按法定披露截止日使用（实际更早可知）。", "- 不按 100 股取整；空仓现金不计利息。"]
    (ROOT / "reports" / "panic_value.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), f"\n完成 {time.time() - tt:.0f}s")


if __name__ == "__main__":
    main()
