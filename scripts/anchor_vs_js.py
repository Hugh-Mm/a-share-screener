"""压舱石 vs 静水回踩：重复多少、收益相关性、一起用的效果、去重规则。

压舱石：每周最后一个交易日按 20 日换手率排名（越低越前），等权 20 只，还在前 40 名就不卖，下一交易日开盘执行
        （和实盘规则一致，复用 scripts/factor_portfolio.py 的 simulate）
静水回踩：因子池前 10% 里的完整版新版 A 信号，最多 5 只，+20% 或满 12 周卖（复用 scripts/small_account.py），随机挑股 200 次
去重版静水回踩：信号股当时已在压舱石持仓里就跳过
组合：两个账户按目标比例分配资金，每月初再平衡一次（再平衡成本忽略）

    python scripts/anchor_vs_js.py
结果：reports/anchor_vs_js.md
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import small_account as sa  # noqa: E402
from factor_portfolio import composite, simulate  # noqa: E402
from screener import store  # noqa: E402

RUNS = 200
MIX = [(1.0, 0.0), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7), (0.0, 1.0)]


def P(x, nd=1):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def Q(x):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:.0f}%"


def stats(e: pd.Series) -> dict:
    r = e.pct_change().dropna()
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    y = sa.yearly(e.values, e.index)
    return {"cagr": (e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1, "mdd": (e / e.cummax() - 1).min(),
            "sharpe": r.mean() / r.std() * np.sqrt(244) if r.std() > 0 else np.nan,
            "train": sa.seg_cagr(e, *sa.TRAIN), "valid": sa.seg_cagr(e, *sa.VALID), "worst": y.min()}


def mix(a: pd.Series, b: pd.Series, wa: float) -> pd.Series:
    """两条净值按 wa : 1-wa 分配，每月第一个交易日再平衡。"""
    ra, rb = a.pct_change().fillna(0).values, b.pct_change().fillna(0).values
    mo = a.index.to_period("M")
    va, vb = wa, 1 - wa
    out = np.empty(len(a))
    for i in range(len(a)):
        if i > 0 and mo[i] != mo[i - 1]:
            t = va + vb
            va, vb = t * wa, t * (1 - wa)
        va *= 1 + ra[i]
        vb *= 1 + rb[i]
        out[i] = va + vb
    return pd.Series(out, index=a.index)


def main():
    t0 = time.time()
    D, w, res, cfg = sa.prepare(extra=True)
    sa.G.update(D)
    dates = D["dates"]
    codes = list(w["close"].columns)
    s0 = D["start_i"]
    sd = dates[s0:]
    n, m = D["C"].shape

    # ---- 压舱石（确定性）
    rebal_i = [i for i in range(s0 - 1, n - 1) if D["is_last"][i]]
    rows = dates[rebal_i]
    sc = composite({"turn": D["turn20_df"]}, D["univ_df"], rows, {"turn": -1})
    cpos = {c: k for k, c in enumerate(codes)}
    sc.columns = [cpos[c] for c in sc.columns]
    rec = {}
    a_curve, _ = simulate(D["O"], D["C"], D["H"], D["lim"], sc, rebal_i, cfg["anchor"]["hold"],
                          cfg["anchor"]["keep_rank"] / cfg["anchor"]["hold"], cfg["backtest"], s0, record=rec)
    anchor = pd.Series(a_curve, index=sd)
    held = np.zeros((n, m), dtype=bool)
    cur = []
    for d in range(s0, n):
        if d in rec:
            cur = rec[d]
        if cur:
            held[d, cur] = True
    print(f"压舱石 年化 {stats(anchor)['cagr']:+.1%}  {time.time() - t0:.0f}s", flush=True)

    # 重叠：静水回踩信号里，当天已在压舱石持仓的比例；因子池里压舱石持仓占比
    a2 = D["a2"]
    sig_n = a2[s0:].sum()
    overlap_sig = (a2 & held)[s0:].sum() / sig_n
    hold_in_pool = (held & D["pool"])[s0:].sum() / held[s0:].sum()
    D["a2_dedup"] = a2 & ~held
    sa.G["a2_dedup"] = D["a2_dedup"]

    # ---- 静水回踩（随机挑股 200 次），原版与去重版
    js = {}
    with mp.get_context("fork").Pool(4) as pool:
        for mode in ("a2", "a2_dedup"):
            rs = pool.map(sa.run_one, [(mode, 5, s) for s in range(RUNS)])
            js[mode] = [pd.Series(r[0], index=sd) for r in rs]
            print(f"{mode} 完成 {time.time() - t0:.0f}s", flush=True)

    # ---- 相关性
    ra = anchor.pct_change().dropna()
    mret = lambda e: e.resample("ME").last().pct_change().dropna()  # noqa: E731
    am = mret(anchor)
    idx = pd.Series(D["idx"][s0:], index=sd)
    im = mret(idx)
    corr = {"day": [], "month": [], "down": [], "idx_js": [], "idx_an": []}
    for e in js["a2"]:
        rj = e.pct_change().dropna()
        corr["day"].append(ra.corr(rj))
        jm = mret(e)
        corr["month"].append(am.corr(jm))
        dn = im < 0
        corr["down"].append(am[dn].corr(jm[dn]))
        corr["idx_js"].append(im.corr(jm))
    corr = {k: float(np.median(v)) for k, v in corr.items() if v}
    corr["idx_an"] = float(im.corr(am))

    # 同涨同跌：按月看两者是否同方向
    same_dir = float(np.median([((mret(e) > 0) == (am > 0)).mean() for e in js["a2"]]))

    # ---- 组合
    def mix_table(key):
        out = []
        for wa, wj in MIX:
            S = [stats(mix(anchor, e, wa)) for e in js[key]] if wj > 0 else [stats(anchor)]
            df = pd.DataFrame(S)
            out.append(dict(wa=wa, wj=wj, **{k: df[k].median() for k in df.columns},
                            lo=df["cagr"].quantile(0.1), hi=df["cagr"].quantile(0.9)))
        return out
    T = {k: mix_table(k) for k in ("a2", "a2_dedup")}
    bi = stats(idx)

    L = ["# 压舱石 vs 静水回踩：重复、相关性、一起用", "",
         f"区间 {sd[0].date()} ~ {sd[-1].date()}，训练期 2017–2022，验证期 2023 至今，成本已扣。",
         "压舱石：按 20 日换手率排名，等权 20 只，跌出前 40 才卖，每周调仓（同实盘）。",
         f"静水回踩：因子池前 10% 里的完整版新版 A，最多 5 只，+20% 或满 12 周卖；同一天多个信号时随机挑，跑 {RUNS} 次取中位。",
         "组合：两个账户按比例分资金，每月初再平衡一次。", "",
         "## 一、重复多少", "",
         f"- 静水回踩的信号里，有 **{Q(overlap_sig)}** 当时已经在压舱石的持仓里。",
         f"- 压舱石的持仓里，平均有 **{Q(hold_in_pool)}** 同时在静水回踩的因子池（前 10%）里。", "",
         "## 二、收益相关性", "",
         "| 指标 | 数值 |", "| --- | --- |",
         f"| 日收益相关系数（压舱石 vs 静水回踩） | **{corr['day']:.2f}** |",
         f"| 月收益相关系数 | **{corr['month']:.2f}** |",
         f"| 沪深300 下跌的月份里的相关系数 | {corr['down']:.2f} |",
         f"| 月收益同涨同跌的比例 | {Q(same_dir)} |",
         f"| 压舱石 vs 沪深300（月） | {corr['idx_an']:.2f} |",
         f"| 静水回踩 vs 沪深300（月） | {corr['idx_js']:.2f} |", "",
         "相关系数 1 = 完全同步，0 = 无关。一般 0.7 以上算高度相关，一起用分散效果有限。", ""]
    for key, title in (("a2", "三、一起用的效果（静水回踩原版）"), ("a2_dedup", "四、一起用的效果（去重版：信号股已在压舱石里就跳过）")):
        L += [f"## {title}", "",
              "| 压舱石 : 静水回踩 | 全程年化（差运气 ~ 好运气） | 训练期 | 验证期 | 最大回撤 | 夏普 | 最差自然年 |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for z in T[key]:
            L.append(f"| {z['wa'] * 100:.0f} : {z['wj'] * 100:.0f} | **{P(z['cagr'])}**（{P(z['lo'])} ~ {P(z['hi'])}） | "
                     f"{P(z['train'])} | {P(z['valid'])} | {P(z['mdd'])} | {z['sharpe']:.2f} | {P(z['worst'])} |")
        L.append("")
    L += [f"沪深300（不含分红）：年化 {P(bi['cagr'])}，训练期 {P(bi['train'])}，验证期 {P(bi['valid'])}，最大回撤 {P(bi['mdd'])}。", "",
          "## 局限", "",
          "- 股票池不含已退市股；行业、股本用现在的数据近似；静水回踩不按 100 股取整。",
          "- 组合再平衡的成本没有扣；静水回踩没信号时的现金不计利息。",
          f"- 用时 {time.time() - t0:.0f} 秒。"]
    out = ROOT / "reports" / "anchor_vs_js.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
