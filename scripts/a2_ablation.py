"""消融检验：因子池前 10% 里的新版 A，哪几条买点条件真正有用？

逐条去掉一个条件、以及几个精简组合，每个版本都看两样东西：
  1. 增量：信号股 12 周 + 20% 止盈（扣成本）收益 − 同一天池子里所有可买股票的平均，按天平均，季度整块自助法 95% 区间
  2. 小账户：5 只、10 只持仓各随机挑 200 次（规则同 scripts/small_account.py），看年化中位、回撤、平均仓位

选版本的规矩：只看训练期挑，验证期用来确认，避免"挑了验证期最好的那个"。

    python scripts/a2_ablation.py
结果：reports/a2_ablation.md
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import small_account as sa  # noqa: E402
from a2_increment import boot_ci  # noqa: E402
from screener import indicators as ind  # noqa: E402

warnings.filterwarnings("ignore", message="Mean of empty slice")
RUNS = 200
TP, COST = 0.20, 0.0035

COND = ["周线向上", "碰10日线", "RSI 35~55", "缩量", "60日线上方", "收盘高于昨日最高", "重新站上5日线", "量比>1.2"]
VARIANTS = {"完整新版 A": COND}
for k in COND:
    VARIANTS[f"去掉 {k}"] = [x for x in COND if x != k]
VARIANTS.update({
    "只用 周线向上": ["周线向上"],
    "周线向上 + 碰10日线 + 缩量（只要回调形态）": ["周线向上", "碰10日线", "缩量"],
    "周线向上 + 碰10日线 + 重新站上5日线": ["周线向上", "碰10日线", "重新站上5日线"],
    "核心 4 条：周线向上 + 缩量 + 重新站上5日线 + 量比": ["周线向上", "缩量", "重新站上5日线", "量比>1.2"],
    "周线向上 + 碰10日线 + 缩量 + 重新站上5日线": ["周线向上", "碰10日线", "缩量", "重新站上5日线"],
})


def P(x, nd=1):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def Q(x):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:.0f}%"


def main():
    t0 = time.time()
    D, w, res, cfg = sa.prepare(extra=True)
    sa.G.update(D)
    dates = D["dates"]
    a = cfg["strategies"]["A2"]
    lb = cfg["daily"]["lookback"]
    c, h, l, v = w["close"], w["high"], w["low"], w["volume"]
    pc_ = ind.prev_valid(c)
    ma10 = c.rolling(a["touch_ma"], min_periods=a["touch_ma"]).mean()
    ma5 = c.rolling(5, min_periods=5).mean()
    ma60 = c.rolling(60, min_periods=60).mean()
    rmin = res["rsi"].rolling(lb, min_periods=1).min()
    comp = {
        "周线向上": res["trend"],
        "碰10日线": (l / ma10).rolling(lb, min_periods=1).min() <= 1 + a["touch_tol"],
        "RSI 35~55": (rmin >= a["rsi_low"]) & (rmin <= a["rsi_high"]),
        "缩量": (v.rolling(5, min_periods=3).mean() / v.rolling(20, min_periods=10).mean()).shift(1) < a["shrink_ratio"],
        "60日线上方": pc_ > ind.prev_valid(ma60) * 0.98,
        "收盘高于昨日最高": c > ind.prev_valid(h),
        "重新站上5日线": (c > ma5) & (pc_ <= ind.prev_valid(ma5)),
        "量比>1.2": v / res["vol_ma"] > a["vol_ratio"],
    }
    comp = {k: x.fillna(False).values.astype(bool) for k, x in comp.items()}
    base = res["filt"].fillna(False).values.astype(bool) & D["pool"]
    full = base.copy()
    for k in COND:
        full &= comp[k]
    chk = res["buy_A2"].fillna(False).values & D["pool"]
    print(f"复现检查：自算 {full.sum()} 个，程序 {chk.sum()} 个，一致 {(full == chk).all()}", flush=True)

    # 前瞻收益：12 周 + 20% 止盈，扣成本
    O, C, lim = D["O"], D["C"], D["lim"]
    n, m = C.shape
    op = np.full((n, m), np.nan)
    op[:-1] = O[1:]
    can_buy = np.isfinite(op) & (op < C * (1 + lim - 0.003))
    op = np.where(can_buy, op, np.nan)
    end = np.full((n, m), np.nan)
    end[:-60] = C[60:]
    R = end / op - 1
    hit = np.zeros((n, m), dtype=bool)
    for k in range(60):
        fut = np.full((n, m), np.nan)
        fut[:-(k + 1)] = C[k + 1:]
        rk = fut / op - 1
        new = ~hit & (rk >= TP)
        R[new] = rk[new]
        hit |= new
    R[~np.isfinite(end / op)] = np.nan
    R -= COST
    del hit, fut, rk, end
    G_ok = D["pool"] & np.isfinite(R)
    cmean = np.nanmean(np.where(G_ok, R, np.nan), axis=1)
    s0 = D["start_i"]
    period = np.where(dates <= pd.Timestamp(sa.TRAIN[1]), "训练期", "验证期")
    yrs = (dates[-1] - dates[s0]).days / 365.25
    print(f"前瞻收益 {time.time() - t0:.0f}s", flush=True)

    rows = []
    for vk, conds in VARIANTS.items():
        sig = base.copy()
        for k in conds:
            sig &= comp[k]
        sig[:s0] = False
        sa.G[vk] = sig
        sa.G[vk][:s0] = False
        ti, ji = np.nonzero(sig & np.isfinite(R))
        d = pd.DataFrame({"date": dates[ti], "ex": R[ti, ji] - cmean[ti], "per": period[ti]})
        row = dict(name=vk, nsig=sig[s0:].sum() / yrs)
        for per in ["训练期", "验证期"]:
            x = d[d["per"] == per]
            mu, lo, hi, pp = boot_ci(x.groupby("date")["ex"].mean())
            row[f"ex_{per}"], row[f"lo_{per}"], row[f"hi_{per}"], row[f"pp_{per}"] = mu, lo, hi, pp
        rows.append(row)
    print(f"增量 {time.time() - t0:.0f}s", flush=True)

    sd = dates[s0:]
    with mp.get_context("fork").Pool(4) as pool:
        for row in rows:
            for N in (5, 10):
                rs = pool.map(sa.run_one, [(row["name"], N, s) for s in range(RUNS)])
                df, _ = sa.summarize([r[0] for r in rs], sd)
                row[f"tr{N}"], row[f"va{N}"] = df.train.median(), df.valid.median()
                row[f"mdd{N}"], row[f"all{N}"] = df.mdd.median(), df.cagr.median()
                row[f"lo{N}"] = df.cagr.quantile(0.1)
                row[f"expo{N}"] = np.mean([r[2] for r in rs])
            print(f"{row['name']}: 5只训练 {row['tr5']:+.1%} 验证 {row['va5']:+.1%}  {time.time() - t0:.0f}s", flush=True)

    T = pd.DataFrame(rows)
    ref = T.iloc[0]
    L = ["# 消融检验：因子池前 10% 里的新版 A，哪几条条件真正有用？", "",
         f"区间 {sd[0].date()} ~ {sd[-1].date()}。训练期 2017–2022，验证期 2023 至今。",
         "所有版本都只在因子池前 10%（低波动 + 低换手 + 低 PB）里找信号，卖法统一：收盘涨到 +20% 或满 12 周，第二天开盘卖。",
         "**增量** = 信号股收益（扣成本）− 同一天池子里所有可买股票的平均，按天平均；括号里是 95% 区间（季度整块自助法）。",
         f"**小账户** = 5 只 / 10 只持仓各随机挑 {RUNS} 次的中位年化。",
         "**挑版本只看训练期，验证期用来确认。** 版本越多，越容易有一个碰巧好看，所以要看两段是否一致。", "",
         "## 一、增量（12 周 + 20% 止盈）", "",
         "| 版本 | 每年信号 | 训练期增量 | 验证期增量 | 训练期比完整版 |", "| --- | --- | --- | --- | --- |"]
    for _, z in T.iterrows():
        L.append(f"| {z['name']} | {z.nsig:.0f} | {P(z['ex_训练期'], 2)}（{P(z['lo_训练期'], 2)} ~ {P(z['hi_训练期'], 2)}） | "
                 f"{P(z['ex_验证期'], 2)}（{P(z['lo_验证期'], 2)} ~ {P(z['hi_验证期'], 2)}） | "
                 f"{P(z['ex_训练期'] - ref['ex_训练期'], 2)} |")
    for N in (5, 10):
        L += ["", f"## {'二' if N == 5 else '三'}、小账户 {N} 只（中位）", "",
              "| 版本 | 训练期年化 | 验证期年化 | 全程年化（差运气 / 中位） | 最大回撤 | 平均仓位 | 训练期比完整版 |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for _, z in T.iterrows():
            L.append(f"| {z['name']} | {P(z[f'tr{N}'])} | {P(z[f'va{N}'])} | {P(z[f'lo{N}'])} / {P(z[f'all{N}'])} | "
                     f"{P(z[f'mdd{N}'])} | {Q(z[f'expo{N}'])} | {P(z[f'tr{N}'] - ref[f'tr{N}'])} |")
    L += ["", "## 局限", "",
          "- 股票池不含已退市股；行业、股本用现在的数据近似；不按 100 股取整。",
          "- 版本较多，有多重比较的风险：单个版本略好可能只是运气，要看两段和两种检验是否一致。",
          f"- 用时 {time.time() - t0:.0f} 秒。"]
    out = ROOT / "reports" / "a2_ablation.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
