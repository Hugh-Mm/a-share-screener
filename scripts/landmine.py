"""排雷测试：哪些股票之后明显容易跑输，买入前应该剔除。

排雷规则（信号日收盘时就能知道，不用未来数据）：
  因子类：20 日波动率、20 日最大单日涨幅、20 日换手率、20 日涨幅 在股票池里最高的 20%；日 RSI > 75；
          近 5 天有过涨停
  基本面：连续 2 季 / 3 季扣非亏损；商誉 / 净资产 > 30%
  信号类：前 5 个交易日（不含当天）出现过标准 A 或 C 的信号（刚放量追涨）
第一部分：被排除的股票，之后 20 个交易日比同一天股票池平均少赚多少（按天平均，季度整块自助法 95% 区间）
第二部分：加到策略上（每条单独加，再把两段都有帮助的合起来）
  A / B / C：用 reports/optimize_*.md 里选出的卖法（不加因子池），5 只账户随机挑 20 次
  静水回踩：5 只账户，随机挑股 100 次（规则同 scripts/small_account.py）
只用训练期决定"有没有帮助"，验证期用来确认。

    python scripts/landmine.py --part abc      # 第一部分 + A/B/C
    python scripts/landmine.py --part js       # 静水回踩
结果：reports/landmine.md（abc 部分），reports/landmine_js.md
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from screener import sources, store, strategy  # noqa: E402
from screener import indicators as ind  # noqa: E402

TRAIN = ("2017-01-01", "2022-12-31")
VALID = ("2023-01-01", "2099-12-31")
NOSTOP = 99.0
EXITS = {  # reports/optimize_*.md 里训练期选出的卖法
    "A": {"atr_mult": NOSTOP, "death_cross": False, "max_hold": 20, "weekly_rsi_overbought": 70, "take_profit_atr": 6.0},
    "B": {"atr_mult": NOSTOP, "death_cross": False, "max_hold": 10, "weekly_rsi_overbought": 70},
    "C": {"atr_mult": NOSTOP, "death_cross": False, "max_hold": 20, "weekly_rsi_overbought": 70, "take_profit_atr": 6.0},
}
C_DROP = ("量比>1.5", "RSI 50~70")       # C 优化后去掉的条件


def P(x, nd=2):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def Q(x):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:.0f}%"


def make_rules(w, res, fund, univ, lim):
    """返回 {规则名: bool ndarray}，True = 应该排除。univ: 股票池（DataFrame bool）。"""
    c, v = w["close"], w["volume"]
    U = univ.values
    rr = c / ind.prev_valid(c) - 1
    vol20 = rr.rolling(20, min_periods=15).std()
    mx20 = rr.rolling(20, min_periods=15).max()
    ret20 = c.ffill() / c.ffill().shift(20) - 1

    def top20(x):
        return (x.where(univ).rank(axis=1, pct=True) > 0.8).fillna(False).values
    pc = ind.prev_valid(c)
    zt = (c >= pc * (1 + lim[None, :] - 0.003)).fillna(False)
    out = {
        "20日波动率最高 20%": top20(vol20),
        "20日最大单日涨幅最高 20%": top20(mx20),
        "20日涨幅最高 20%": top20(ret20),
        "日RSI > 75": (res["rsi"] > 75).fillna(False).values,
        "近 5 天有涨停": zt.rolling(5, min_periods=1).max().astype(bool).values,
        "连续 2 季扣非亏损": (fund["loss_streak"] >= 2).fillna(False).values,
        "连续 3 季扣非亏损": (fund["loss_streak"] >= 3).fillna(False).values,
        "商誉 / 净资产 > 30%": (fund["gw_ratio"] > 0.3).fillna(False).values,
        "前 5 天出现过 A 或 C 信号": (res["buy_A"].fillna(False) | res["buy_C"].fillna(False)).astype(float)
        .shift(1).rolling(5, min_periods=1).max().fillna(0).astype(bool).values,
    }
    if "turn20" in res:
        out["20日换手率最高 20%"] = top20(res["turn20"])
    return {k: x & U for k, x in out.items()}


def boot(day: pd.Series, B=1000, seed=0):
    s = day.dropna()
    if len(s) < 20:
        return np.nan, np.nan, np.nan
    blocks = [g.values for _, g in s.groupby(s.index.to_period("Q"))]
    rng = np.random.default_rng(seed)
    m = [np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), len(blocks))]).mean() for _ in range(B)]
    return s.mean(), np.quantile(m, 0.025), np.quantile(m, 0.975)


def part_abc():
    import abc_optimize as ao
    import backtest as bt
    t0 = time.time()
    from legacy_abc import legacy
    cfg = legacy(yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")))
    ctx = bt.prepare(cfg, ao.START)
    w = ctx["w"]
    codes, dates = ctx["codes"], ctx["dates"]
    res = strategy.compute(w, names=ctx["names"], factor=ctx["factor"], idx_close=ctx["idx_close"], cfg=cfg,
                           ind_rank=ctx["ind_rank"], rs_rank=ctx["rsr"], fund=ctx["fund"])
    fac = ctx["factor"].reindex(codes)
    qfq = w["close"] / fac.values
    fund = ctx["fund"]
    names = ctx["names"].reindex(codes).fillna("")
    not_st = ~(names.str.upper().str.contains("ST") | names.str.contains("退")).values
    univ = (w["close"].notna().cumsum() >= 60) & w["close"].notna() & not_st & (res["amt20"] >= 3e7) & (fund["float_mv"] >= 1e9)
    res["turn20"] = (w["volume"] * 100 * qfq / fund["float_mv"]).rolling(20, min_periods=10).mean()
    lim = np.array([sources.limit_pct(c, names.get(c, "")) for c in codes])
    rules = make_rules(w, res, fund, univ, lim)
    print(f"规则 {time.time() - t0:.0f}s", flush=True)

    # 第一部分：被排除股票之后 20 天相对同日股票池
    C = w["close"].ffill().values
    O = w["open"].values
    n = len(dates)
    op = np.full(C.shape, np.nan)
    op[:-1] = O[1:]
    fut = np.full(C.shape, np.nan)
    fut[:-20] = C[20:]
    with np.errstate(all="ignore"):
        R = fut / op - 1
    U = univ.values & np.isfinite(R)
    with np.errstate(all="ignore"):
        umean = np.nanmean(np.where(U, R, np.nan), axis=1)
    s0 = int(dates.searchsorted(ao.START))
    per = np.where(dates <= pd.Timestamp(TRAIN[1]), "训练期", "验证期")
    L = ["# 排雷测试：哪些股票买入前应该剔除", "",
         f"区间 2017-01 ~ {dates[-1].date()}。训练期 2017–2022，验证期 2023 至今。股票池：非ST、上市满 60 天、20 日均成交额≥3000 万、流通市值≥10 亿。", "",
         "## 一、被排除的股票之后表现如何", "",
         "第二天开盘买、持有 20 个交易日，减去同一天股票池平均（未扣成本），按天平均；括号里是 95% 区间（季度整块自助法）。"
         "**两段都显著为负**，才说明这条规则真能排掉\"雷\"。", "",
         "| 规则 | 被排除的比例 | 训练期：之后少赚 | 验证期：之后少赚 | 判断 |", "| --- | --- | --- | --- | --- |"]
    good1 = []
    for k, m in rules.items():
        mm = m & U
        frac = mm[s0:].sum() / U[s0:].sum()
        cells, sig = [], []
        for p_ in ("训练期", "验证期"):
            rows = (per == p_) & (np.arange(n) >= s0)
            ex = np.where(mm, R - umean[:, None], np.nan)[rows]
            with np.errstate(all="ignore"):
                day = pd.Series(np.nanmean(ex, axis=1), index=dates[rows])
            mu, lo, hi = boot(day)
            cells.append(f"{P(mu)}（{P(lo)} ~ {P(hi)}）")
            sig.append(hi < 0)
        verdict = "**有效：两段都显著跑输**" if all(sig) else ("训练期显著跑输" if sig[0] else "不明显")
        if all(sig):
            good1.append(k)
        L.append(f"| {k} | {Q(frac)} | {cells[0]} | {cells[1]} | {verdict} |")
    print(f"第一部分 {time.time() - t0:.0f}s", flush=True)

    # 第二部分：A/B/C
    R_ = ao.Runner("A", ctx, cfg, res, w)
    L += ["", "## 二、加到 A / B / C 上（用优化后的卖法，不加因子池）", "",
          "每条规则单独加：信号股当天命中这条规则就不买。\"✓\" = 训练期账户年化和每笔按天平均都变好。", ""]
    summary = {}
    for which in ("A", "B", "C"):
        comp, base = ao.components(which, w, res, cfg, codes)
        full = base.copy()
        for k2, x in comp.items():
            if which == "C" and k2 in C_DROP:
                continue
            full &= x
        ex = EXITS[which]
        z0 = R_.run(full, ex, f"{which}:base")
        L += [f"### 标准 {which} {cfg['strategies'][which]['name']}", ""] + ao.HEAD + [ao.row("不排雷", z0)]
        helped = []
        for k, m in rules.items():
            z = R_.run(full & ~m, ex, f"{which}:{k}")
            ok = (z["cagr_tr"] > z0["cagr_tr"]) and ((z.get("tr_day") or -9) > (z0.get("tr_day") or -9))
            L.append(ao.row(f"排除：{k}", z) + (" ✓" if ok else ""))
            if ok:
                helped.append(k)
        mm = full.copy()
        for k in helped:
            mm &= ~rules[k]
        zc = R_.run(mm, ex, f"{which}:combo:{','.join(helped)}")
        L += [ao.row(f"合并：排除 {len(helped)} 条 ✓ 规则", zc), ""]
        summary[which] = (z0, zc, helped)
        print(which, helped, f"{time.time() - t0:.0f}s", flush=True)
    L += ["## 三、小结", "", "| 标准 | 有帮助的规则 | 不排雷：账户年化（训练 / 验证） | 排雷后：账户年化（训练 / 验证） | 最大回撤（前 → 后） |",
          "| --- | --- | --- | --- | --- |"]
    for which, (z0, zc, helped) in summary.items():
        L.append(f"| {which} | {'、'.join(helped) or '无'} | {P(z0['cagr_tr'], 1)} / {P(z0['cagr_va'], 1)} | "
                 f"**{P(zc['cagr_tr'], 1)} / {P(zc['cagr_va'], 1)}** | {P(z0['mdd'], 1)} → {P(zc['mdd'], 1)} |")
    L += ["", f"第一部分两段都显著跑输的规则：{'、'.join(good1) or '无'}。", "",
          "## 局限", "", "- 比较了很多组合，训练期挑出来的规则有运气成分；要看验证期。",
          "- 商誉、亏损按法定披露截止日使用；ST 按现在的名称；不含已退市股（真实的\"雷\"更多，排雷的作用可能被低估）。",
          f"- 用时 {time.time() - t0:.0f} 秒。"]
    (ROOT / "reports" / "landmine.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def part_js():
    import small_account as sa
    from anchor_vs_js import stats
    t0 = time.time()
    D, w, res, cfg = sa.prepare(extra=True)
    codes = list(w["close"].columns)
    uni = store.read_meta("universe").set_index("code")["name"]
    lim = np.array([sources.limit_pct(c, uni.get(c, "")) for c in codes])
    res["turn20"] = D["turn20_df"]
    rules = make_rules(w, res, D["fund"], D["univ_df"], lim)
    for k, m in rules.items():
        D[f"a2|{k}"] = D["a2"] & ~m
    sa.G.update(D)
    sd = D["dates"][D["start_i"]:]
    out = {}
    with mp.get_context("fork").Pool(4) as pool:
        for k in ["不排雷"] + list(rules):
            mode = "a2" if k == "不排雷" else f"a2|{k}"
            rs = pool.map(sa.run_one, [(mode, 5, s) for s in range(100)])
            out[k] = pd.DataFrame([stats(pd.Series(r[0], index=sd)) for r in rs])
            print(k, f"{out[k].cagr.median():+.1%}", f"{time.time() - t0:.0f}s", flush=True)
    b = out["不排雷"]
    helped = [k for k in rules if out[k].train.median() > b.train.median() and out[k].cagr.median() > b.cagr.median()]
    if helped:
        m = D["a2"].copy()
        for k in helped:
            m &= ~rules[k]
        sa.G["a2|combo"] = m
        with mp.get_context("fork").Pool(4) as pool:
            rs = pool.map(sa.run_one, [("a2|combo", 5, s) for s in range(100)])
        out[f"合并：排除 {len(helped)} 条 ✓ 规则"] = pd.DataFrame([stats(pd.Series(r[0], index=sd)) for r in rs])
    L = ["# 排雷测试：静水回踩", "",
         f"静水回踩（因子池前 10% + 完整版新版 A，+20% 或满 12 周卖），5 只账户随机挑股 100 次取中位，已扣成本、含分红。"
         "每条规则单独加：信号股当天命中就不买。\"✓\" = 训练期年化和全程年化都变好。", "",
         "| 方案 | 年化（差运气 / 中位） | 训练期 | 验证期 | 最大回撤 | 夏普 | 最差自然年 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for k, df in out.items():
        mark = " ✓" if k in helped else ""
        L.append(f"| {'不排雷' if k == '不排雷' else ('排除：' + k if not k.startswith('合并') else k)}{mark} | "
                 f"{P(df.cagr.quantile(.1), 1)} / **{P(df.cagr.median(), 1)}** | {P(df.train.median(), 1)} | {P(df.valid.median(), 1)} | "
                 f"{P(df.mdd.median(), 1)} | {df.sharpe.median():.2f} | {P(df.worst.median(), 1)} |")
    L += ["", f"用时 {time.time() - t0:.0f} 秒。"]
    (ROOT / "reports" / "landmine_js.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="abc")
    a = ap.parse_args()
    part_abc() if a.part == "abc" else part_js()
