"""资金不够买齐压舱石 20 只时：只买前 5 / 10 只，或者从名单里挑几只，会怎样？

压舱石按 20 日换手率排名（越低越前），每周调仓，下一交易日开盘执行，成本已扣。
  固定前 N 名：持有排名前 N，跌出前 2N 才卖（N = 20 就是实盘的压舱石）
  名单里随便挑 N 只：已持有的还在前 3N 名就不卖，空位从前 3N 名里随机补（模拟"只买得起其中几只"），跑 200 次
另外把"压舱石前 5 名 + 净水回踩"按 50:50 组合，看小账户两个都做的效果。

    python scripts/anchor_small.py
结果：reports/anchor_small.md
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
from anchor_vs_js import mix, stats  # noqa: E402
from factor_portfolio import composite, simulate  # noqa: E402

RUNS = 200


def P(x, nd=1):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def main():
    t0 = time.time()
    D, w, res, cfg = sa.prepare(extra=True)
    codes = list(w["close"].columns)
    s0, dates = D["start_i"], D["dates"]
    sd = dates[s0:]
    n = len(dates)
    univ, turn = D["univ_df"], D["turn20_df"]
    D["rank_n"] = turn.where(univ).rank(axis=1).values.astype(np.float32)        # 1 = 换手最低
    sa.G.update(D)

    rebal_i = [i for i in range(s0 - 1, n - 1) if D["is_last"][i]]
    rows = dates[rebal_i]
    sc = composite({"turn": turn}, univ, rows, {"turn": -1})
    cpos = {c: k for k, c in enumerate(codes)}
    sc.columns = [cpos[c] for c in sc.columns]
    det = {}
    for N in (20, 10, 5, 3):
        cv, to = simulate(D["O"], D["C"], D["H"], D["lim"], sc, rebal_i, N, 2.0, cfg["backtest"], s0)
        det[N] = pd.Series(cv, index=sd)
        print(f"前 {N} 名 年化 {stats(det[N])['cagr']:+.1%}  {time.time() - t0:.0f}s", flush=True)

    rnd, jsc = {}, []
    with mp.get_context("fork").Pool(4) as pool:
        for N in (10, 5, 3):
            rs = pool.map(sa.run_one, [("weekly", N, s) for s in range(RUNS)])
            rnd[N] = pd.DataFrame([stats(pd.Series(r[0], index=sd)) for r in rs])
            print(f"随机 {N} 只 完成 {time.time() - t0:.0f}s", flush=True)
        rs = pool.map(sa.run_one, [("a2", 5, s) for s in range(RUNS)])
        jsc = [pd.Series(r[0], index=sd) for r in rs]

    idx = pd.Series(D["idx"][s0:], index=sd)
    L = ["# 资金不够买齐压舱石时：只买几只会怎样？", "",
         f"区间 {sd[0].date()} ~ {sd[-1].date()}，训练期 2017–2022，验证期 2023 至今，成本已扣，不按 100 股取整。", "",
         "## 一、固定买排名最前的 N 只（跌出前 2N 名才卖）", "",
         "| 持有 | 年化 | 训练期 | 验证期 | 最大回撤 | 夏普 | 最差自然年 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for N, e in det.items():
        z = stats(e)
        L.append(f"| 前 {N} 名{'（实盘压舱石）' if N == 20 else ''} | **{P(z['cagr'])}** | {P(z['train'])} | {P(z['valid'])} | "
                 f"{P(z['mdd'])} | {z['sharpe']:.2f} | {P(z['worst'])} |")
    bi = stats(idx)
    L.append(f"| 沪深300（不含分红） | {P(bi['cagr'])} | {P(bi['train'])} | {P(bi['valid'])} | {P(bi['mdd'])} | {bi['sharpe']:.2f} | {P(bi['worst'])} |")
    L += ["", f"## 二、从名单里随便挑 N 只（前 3N 名内随机补位，{RUNS} 次）", "",
          "| 持有 | 年化：差运气 / 中位 / 好运气 | 训练期（中位） | 验证期（中位） | 最大回撤（中位 / 差运气） | 最差自然年（中位） |",
          "| --- | --- | --- | --- | --- | --- |"]
    for N, df in rnd.items():
        L.append(f"| {N} 只 | {P(df.cagr.quantile(.1))} / **{P(df.cagr.median())}** / {P(df.cagr.quantile(.9))} | "
                 f"{P(df.train.median())} | {P(df.valid.median())} | {P(df.mdd.median())} / {P(df.mdd.quantile(.1))} | "
                 f"{P(df.worst.median())} |")
    L += ["", "## 三、小账户两个都做：压舱石前 5 名 + 净水回踩 5 只，各一半资金（每月初再平衡）", "",
          "| 方案 | 年化：差运气 / 中位 / 好运气 | 训练期 | 验证期 | 最大回撤 | 夏普 | 最差自然年 |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, curves in (("只做净水回踩（5 只）", jsc), ("压舱石前 5 + 净水回踩 5，各 50%", [mix(det[5], e, 0.5) for e in jsc])):
        df = pd.DataFrame([stats(e) for e in curves])
        L.append(f"| {name} | {P(df.cagr.quantile(.1))} / **{P(df.cagr.median())}** / {P(df.cagr.quantile(.9))} | "
                 f"{P(df.train.median())} | {P(df.valid.median())} | {P(df.mdd.median())} | {df.sharpe.median():.2f} | "
                 f"{P(df.worst.median())} |")
    z = stats(det[5])
    L.append(f"| 只做压舱石前 5 | {P(z['cagr'])} | {P(z['train'])} | {P(z['valid'])} | {P(z['mdd'])} | {z['sharpe']:.2f} | {P(z['worst'])} |")
    L += ["", "## 局限", "", "- 股票池不含已退市股；不按 100 股取整（小资金实际偏离更大）。", f"- 用时 {time.time() - t0:.0f} 秒。"]
    out = ROOT / "reports" / "anchor_small.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
