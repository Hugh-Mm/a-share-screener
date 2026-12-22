"""大盘强弱用哪个指数判断：沪深300、上证指数、深证成指，以及"三个都强""三个里两个强"。

强势 = 指数收盘在 20 周均线上方（周线按"截至当天"计算，和实盘一致）。
一、各规则强势天数占比、一年切换几次、彼此一致的比例
二、强势 / 弱势时，之后 20 个交易日沪深300 和全市场等权的平均涨幅（判断"弱势少做"有没有道理）
三、加到策略上：
  净水回踩（5 只，随机挑股 200 次）：弱势时不开新仓（已持有的照常按 +20% / 12 周卖）
  压舱石（20 只）：弱势时只保留一半仓位
  对比不加大盘过滤

    python scripts/market_filter.py
结果：reports/market_filter.md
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
from anchor_vs_js import stats  # noqa: E402
from factor_portfolio import composite, simulate  # noqa: E402
from screener import sources, store, strategy  # noqa: E402

RUNS = 200


def P(x, nd=1):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def Q(x):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:.0f}%"


def main():
    t0 = time.time()
    D, w, res, cfg = sa.prepare(extra=True)
    dates, s0 = D["dates"], D["start_i"]
    sd = dates[s0:]
    n = len(dates)
    codes = list(w["close"].columns)

    idx = {"沪深300": store.read_meta("index").set_index("date")["close"].astype(float)}
    for name, code in (("上证指数", "zs_1A0001"), ("深证成指", "zs_399001")):
        x = sources.ths_kline(code, "00", "2015-06-01")
        idx[name] = x.set_index("date")["close"].astype(float)
    for k in idx:
        idx[k].index = pd.to_datetime(idx[k].index)
        idx[k] = idx[k].reindex(dates.union(idx[k].index)).ffill().reindex(dates)
    ok = {k: strategy.market_state(v, cfg["market"]["weekly_ma"])["ok"].fillna(False).values for k, v in idx.items()}
    cnt = ok["沪深300"].astype(int) + ok["上证指数"].astype(int) + ok["深证成指"].astype(int)
    rules = {"沪深300（现在用的）": ok["沪深300"], "上证指数": ok["上证指数"], "深证成指": ok["深证成指"],
             "三个都强": cnt == 3, "三个里两个强": cnt >= 2, "任一个强": cnt >= 1}
    print(f"指数 {time.time() - t0:.0f}s", flush=True)

    per = np.where(dates <= pd.Timestamp(sa.TRAIN[1]), "训练期", "验证期")
    yrs = (sd[-1] - sd[0]).days / 365.25
    L = ["# 大盘强弱用哪个指数判断", "",
         f"区间 {sd[0].date()} ~ {sd[-1].date()}，训练期 2017–2022，验证期 2023 至今。强势 = 收盘在 20 周均线上方。", "",
         "## 一、各规则的基本情况", "",
         "| 规则 | 强势天数占比 | 每年切换次数 | 和沪深300 判断一致的天数 |", "| --- | --- | --- | --- |"]
    base = rules["沪深300（现在用的）"][s0:]
    for k, v in rules.items():
        x = v[s0:]
        sw = (x[1:] != x[:-1]).sum() / yrs
        L.append(f"| {k} | {Q(x.mean())} | {sw:.1f} | {Q((x == base).mean())} |")

    # 二、强弱之后 20 天的涨幅
    C = D["C"]
    univ = D["univ_df"].values
    fwd = np.full(n, np.nan)
    with np.errstate(all="ignore"):
        r20 = np.full(C.shape, np.nan)
        r20[:-20] = C[20:] / C[:-20] - 1
        fwd[:] = np.nanmean(np.where(univ, r20, np.nan), axis=1)
    h3 = idx["沪深300"].values
    f300 = np.full(n, np.nan)
    f300[:-20] = h3[20:] / h3[:-20] - 1
    L += ["", "## 二、判断为强势 / 弱势之后 20 个交易日的平均涨幅", "",
          "全市场等权 = 股票池里所有股票等权平均（含分红）。强势减弱势的差越大，说明这个规则越有用。", "",
          "| 规则 | 段 | 强势后：沪深300 / 全市场 | 弱势后：沪深300 / 全市场 | 差（全市场） |", "| --- | --- | --- | --- | --- |"]
    for k, v in rules.items():
        for p_ in ("训练期", "验证期"):
            m = (per == p_) & (np.arange(n) >= s0) & np.isfinite(fwd)
            a, b = m & v, m & ~v
            L.append(f"| {k} | {p_} | {P(np.nanmean(f300[a]), 2)} / {P(np.nanmean(fwd[a]), 2)} | "
                     f"{P(np.nanmean(f300[b]), 2)} / {P(np.nanmean(fwd[b]), 2)} | {P(np.nanmean(fwd[a]) - np.nanmean(fwd[b]), 2)} |")
    print(f"前瞻 {time.time() - t0:.0f}s", flush=True)

    # 三、策略
    for k, v in rules.items():
        D[f"a2|{k}"] = D["a2"] & v[:, None]
    sa.G.update(D)
    js = {}
    with mp.get_context("fork").Pool(4) as pool:
        for k in ["不加大盘过滤"] + list(rules):
            mode = "a2" if k == "不加大盘过滤" else f"a2|{k}"
            rs = pool.map(sa.run_one, [(mode, 5, s) for s in range(RUNS)])
            df = pd.DataFrame([stats(pd.Series(r[0], index=sd)) for r in rs])
            js[k] = (df, np.mean([r[2] for r in rs]))
            print(f"净水回踩 {k} {df.cagr.median():+.1%} {time.time() - t0:.0f}s", flush=True)
    rebal_i = [i for i in range(s0 - 1, n - 1) if D["is_last"][i]]
    rows = dates[rebal_i]
    sc = composite({"turn": D["turn20_df"]}, D["univ_df"], rows, {"turn": -1})
    cpos = {c: j for j, c in enumerate(codes)}
    sc.columns = [cpos[c] for c in sc.columns]
    an = {}
    for k in ["不加大盘过滤"] + list(rules):
        ex = None if k == "不加大盘过滤" else np.where(rules[k][rebal_i], 1.0, 0.5)
        cv, _ = simulate(D["O"], D["C"], D["H"], D["lim"], sc, rebal_i, 20, 2.0, cfg["backtest"], s0, ex)
        an[k] = stats(pd.Series(cv, index=sd))

    L += ["", "## 三、加到策略上（已扣成本、含分红）", "",
          f"### 净水回踩（5 只，随机挑股 {RUNS} 次取中位）：弱势时不开新仓", "",
          "| 大盘规则 | 年化（差运气 / 中位） | 训练期 | 验证期 | 最大回撤 | 夏普 | 最差自然年 | 平均仓位 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, (df, expo) in js.items():
        L.append(f"| {k} | {P(df.cagr.quantile(.1))} / **{P(df.cagr.median())}** | {P(df.train.median())} | "
                 f"{P(df.valid.median())} | {P(df.mdd.median())} | {df.sharpe.median():.2f} | {P(df.worst.median())} | {Q(expo)} |")
    L += ["", "### 压舱石（20 只）：弱势时只留一半仓位", "",
          "| 大盘规则 | 年化 | 训练期 | 验证期 | 最大回撤 | 夏普 | 最差自然年 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for k, z in an.items():
        L.append(f"| {k} | **{P(z['cagr'])}** | {P(z['train'])} | {P(z['valid'])} | {P(z['mdd'])} | {z['sharpe']:.2f} | {P(z['worst'])} |")
    L += ["", "## 局限", "", "- 股票池不含已退市股；净水回踩不按 100 股取整；空仓现金不计利息。",
          "- 指数数据来自同花顺（不复权的价格指数，不含分红）。", f"- 用时 {time.time() - t0:.0f} 秒。"]
    out = ROOT / "reports" / "market_filter.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
