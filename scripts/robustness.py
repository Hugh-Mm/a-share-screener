"""低换手组合的稳健性检验：逐项改变一个设定，看结果是否稳定。

    python scripts/robustness.py
结果：reports/robustness.md
"""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import factor_portfolio as FP  # noqa: E402
from factor_test import build_factors  # noqa: E402
from screener import fundpanel, sources, store, strategy  # noqa: E402


def main():
    t0 = time.time()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    df = store.load_daily("2016-01-01")
    w = strategy.to_wide(df)
    del df
    codes, dates = list(w["close"].columns), w["close"].index
    fac = store.read_meta("factors").set_index("code")["factor"].reindex(codes)
    uni = store.read_meta("universe").set_index("code")["name"]
    idx = store.read_meta("index").set_index("date")["close"].astype(float)
    idx.index = pd.to_datetime(idx.index)
    ind = store.read_meta("industry").set_index("code")
    F, univ0 = build_factors(w, cfg, fac, uni, idx, ind.reset_index(), store.read_meta("shares").set_index("code"))
    qfq = w["close"] / fac.values
    fund = fundpanel.build(dates, codes, qfq, cfg, live=False)
    univ0 = univ0 & ~fund["unlock_bad"].fillna(False) & ~(fund["loss_streak"] >= 4).fillna(False)
    amount = w["volume"] * 100 * qfq
    amt20 = amount.rolling(20, min_periods=10).mean()
    fmv = fund["float_mv"]
    to_daily = amount / fmv
    print(f"准备 {time.time() - t0:.0f}s", flush=True)

    O, C, H = w["open"].values, w["close"].ffill().values, w["high"].values
    lim = np.array([sources.limit_pct(x, uni.get(x, "")) for x in codes])
    start_i = int(dates.searchsorted(pd.Timestamp(FP.START)))
    wk = dates.to_period("W-FRI")
    mo = dates.to_period("M")

    def rebal(kind="W", weekday=None):
        if kind == "M":
            last = np.r_[mo[1:] != mo[:-1], True]
            return [i for i in range(start_i - 1, len(dates) - 1) if last[i]]
        if weekday is not None:
            return [i for i in range(start_i - 1, len(dates) - 1) if dates[i].weekday() == weekday]
        last = np.r_[wk[1:] != wk[:-1], True]
        ri = [i for i in range(start_i - 1, len(dates) - 1) if last[i]]
        return ri[::2] if kind == "2W" else ri

    def run(label, window=20, N=20, kind="W", weekday=None, univ=None, slip=None, shock=0.0, seeds=1, record=None):
        ri = rebal(kind, weekday)
        rows = dates[ri]
        u = univ0 if univ is None else univ
        f = to_daily.rolling(window, min_periods=max(3, window // 2)).mean()
        sc = (1 - f.loc[rows].where(u.loc[rows]).rank(axis=1, pct=True)).where(u.loc[rows])
        sc.columns = list(range(len(codes)))
        bc = copy.deepcopy(cfg["backtest"])
        if slip is not None:
            bc["slippage"] = slip
        res = []
        for sd in range(seeds):
            eq, to = FP.simulate(O, C, H, lim, sc, ri, N, 2.0, bc, start_i, shock_p=shock, seed=sd,
                                 record=record if sd == 0 else None)
            e = pd.Series(eq, index=dates[start_i:])
            res.append((FP.stats(e), FP.seg(e, *FP.TRAIN), FP.seg(e, *FP.VALID), to, e))
        res.sort(key=lambda x: x[0]["cagr"])
        a, t, v, to, e = res[len(res) // 2]
        yrs = (e.index[-1] - e.index[0]).days / 365.25
        y = e.groupby(e.index.year).last()
        prev = pd.concat([pd.Series([e.iloc[0]], index=[y.index[0] - 1]), y]).shift(1).iloc[1:]
        yr = y / prev - 1
        rng_ = f"{res[0][0]['cagr'] * 100:+.1f}% ~ {res[-1][0]['cagr'] * 100:+.1f}%" if seeds > 1 else ""
        print(f"{label}: 年化 {a['cagr']:+.1%} 回撤 {a['mdd']:.1%}  {time.time() - t0:.0f}s", flush=True)
        return {"label": label, "a": a, "t": t, "v": v, "to": to / yrs, "pos_years": int((yr > 0).sum()),
                "n_years": len(yr), "rng": rng_}

    groups = []
    rec = {}
    base = run("基准：20日换手 持20只 每周", record=rec)
    groups.append(("换手率窗口", [run(f"{k}日", window=k) if k != 20 else dict(base, label="20日（基准）")
                                 for k in (5, 10, 20, 60, 120)]))
    groups.append(("持有数量", [run(f"{n}只", N=n) if n != 20 else dict(base, label="20只（基准）")
                               for n in (10, 15, 20, 30, 50)]))
    groups.append(("调仓频率", [dict(base, label="每周（基准）"), run("每两周", kind="2W"), run("每月", kind="M")]))
    groups.append(("调仓日（在这天收盘打分，下一交易日调仓）",
                   [run(["周一", "周二", "周三", "周四", "周五"][d], weekday=d) for d in range(5)]))
    gl = []
    for a_ in (3e7, 5e7, 1e8):
        for m_ in (1e9, 3e9, 5e9):
            if a_ == 3e7 and m_ == 1e9:
                gl.append(dict(base, label="成交额≥3000万 市值≥10亿（基准）"))
                continue
            u = univ0 & (amt20 >= a_) & (fmv >= m_)
            gl.append(run(f"成交额≥{a_ / 1e4:.0f}万 市值≥{m_ / 1e8:.0f}亿", univ=u))
    groups.append(("股票池门槛", gl))
    groups.append(("滑点（单边）", [dict(base, label="0.1%（基准）"), run("0.2%", slip=0.002), run("0.3%", slip=0.003)]))
    groups.append(("退市压力测试（每只持仓每年暴跌 40% 的概率，跑 10 次取中位数）",
                   [dict(base, label="0%（基准）")] + [run(f"{p * 100:.0f}%", shock=p, seeds=10) for p in (0.01, 0.03, 0.05)]))

    P = lambda x: "-" if x is None or not np.isfinite(x) else f"{x * 100:+.1f}%"  # noqa: E731
    hs = FP.stats(idx.reindex(dates[start_i:]).ffill())
    L = ["# 低换手组合稳健性检验", "",
         f"基准方案：股票池内 20 日换手率最低的 20 只，每周调仓，已持有的在前 40 名内不卖。区间 {dates[start_i].date()} ~ {dates[-1].date()}，已扣成本。",
         f"同期沪深300 年化 {P(hs['cagr'])}，最大回撤 {P(hs['mdd'])}。每次只改变一个设定。", ""]
    for g, rows_ in groups:
        L += [f"## {g}", "", "| 设定 | 年化 | 最大回撤 | 夏普 | 训练期年化 | 验证期年化 | 赚钱年数 | 年换手 | 10次范围 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in rows_:
            L.append(f"| {r['label']} | {P(r['a']['cagr'])} | {P(r['a']['mdd'])} | {r['a']['sharpe']:.2f} | "
                     f"{P(r['t']['cagr'])} | {P(r['v']['cagr'])} | {r['pos_years']}/{r['n_years']} | {r['to']:.1f} | {r['rng']} |")
        L.append("")

    # 持仓构成
    recs = sorted(rec.items())
    yr_ind, yr_mv = {}, {}
    sw1 = ind["industry"].reindex(codes).values
    for d, js in recs:
        y = dates[d].year
        yr_ind.setdefault(y, []).extend(sw1[j] for j in js)
        mv = fmv.iloc[d, js].values
        yr_mv.setdefault(y, []).extend(mv[np.isfinite(mv)] / 1e8)
    L += ["## 持仓构成（基准方案）", "", "| 年份 | 前三大行业（占持仓次数） | 流通市值中位数（亿） | 流通市值 25%~75% 分位（亿） |",
          "| --- | --- | --- | --- |"]
    for y in sorted(yr_ind):
        s = pd.Series(yr_ind[y]).value_counts(normalize=True).head(3)
        mv = np.array(yr_mv[y])
        L.append(f"| {y} | " + "、".join(f"{k} {v * 100:.0f}%" for k, v in s.items()) +
                 f" | {np.median(mv):.0f} | {np.percentile(mv, 25):.0f} ~ {np.percentile(mv, 75):.0f} |")
    L += ["", f"用时 {time.time() - t0:.0f} 秒。"]
    (ROOT / "reports" / "robustness.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
