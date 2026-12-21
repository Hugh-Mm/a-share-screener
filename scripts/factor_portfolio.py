"""每周调仓的多因子组合回测。

打分：低波动（20日）、短期反转（20日涨幅低）、低换手（20日）、低 PB，各算全市场百分位后等权相加。
股票池：非ST、上市满60天、20日均成交额≥3000万、流通市值≥10亿、30天内无大额解禁、非连续4季扣非亏损。
调仓：每周最后一个交易日收盘打分，下一个交易日开盘调仓；等权买入前 N 只。
降换手：已持有的股票只要还在前 buffer×N 名就继续拿。
成本：佣金 0.025%×2、印花税 0.05%、滑点 0.1%×2；开盘涨停买不进，一字跌停或停牌卖不出。

    python scripts/factor_portfolio.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from factor_test import build_factors  # noqa: E402
from screener import sources, store, strategy  # noqa: E402
from screener import fundpanel  # noqa: E402

START = "2017-01-01"
TRAIN = ("2017-01-01", "2022-12-31")
VALID = ("2023-01-01", "2099-12-31")
FACTORS = {  # 因子名 → 方向（+1 越大越好，-1 越小越好）
    "20日波动率": -1, "20日涨幅（短期反转）": -1, "20日换手率": -1, "账面市值比 BP（1/PB）": +1,
}


def composite(F, univ, rows, use: dict):
    """调仓日的综合分（只在股票池内排名）。"""
    s = None
    for name, d in use.items():
        x = F[name].loc[rows].where(univ.loc[rows])
        pct = x.rank(axis=1, pct=True)
        if d < 0:
            pct = 1 - pct
        s = pct if s is None else s.add(pct, fill_value=np.nan)
    s = s / len(use)
    return s.where(univ.loc[rows])


def simulate(O, C, H, lim, score, rebal_i, N, buffer, bc, start_i, expo=None,
             shock_p=0.0, shock_loss=0.4, seed=0, record=None):
    """组合模拟。score：调仓日 × 股票 的综合分（DataFrame，行=调仓信号日）。
    expo：每个调仓信号日的目标仓位比例（0~1），None 表示满仓。
    shock_p：压力测试，每只持仓每年遭遇一次 −shock_loss 暴跌的概率（模拟被 ST / 退市）。
    record：传入 dict 时，记录每个调仓执行日的持仓列号。"""
    rng = np.random.default_rng(seed)
    p_day = 1 - (1 - shock_p) ** (1 / 244) if shock_p else 0.0
    slip, comm, stamp = bc["slippage"], bc["commission"], bc["stamp_tax"]
    n, m = C.shape
    cash, hold = 1.0, {}                 # hold: j -> 股数（以净值为单位的"份"）
    last = np.full(m, np.nan)
    curve, turnover = [], 0.0
    plan = {}                             # 执行日 -> (目标列表, 目标仓位)
    for k, i in enumerate(rebal_i):
        if i + 1 < n:
            row = score.iloc[k]
            row = row[row.notna()].sort_values(ascending=False)
            plan[i + 1] = (list(row.index), float(expo[k]) if expo is not None else 1.0)
    for d in range(start_i, n):
        if d in plan:
            ranked, ex = plan[d]
            top = ranked[:N]
            keep_zone = set(ranked[: int(N * buffer)])
            eq = cash + sum(sh * (O[d, j] if np.isfinite(O[d, j]) else last[j]) for j, sh in hold.items())
            target_n = max(1, int(round(N * ex)))
            # 1) 卖出：不在保留区，或需要降仓
            keep = [j for j in hold if j in keep_zone]
            keep.sort(key=lambda j: ranked.index(j))
            keep = keep[:target_n]
            for j in list(hold):
                if j in keep:
                    continue
                op, pv = O[d, j], C[d - 1, j]
                if not np.isfinite(op) or (np.isfinite(pv) and H[d, j] <= pv * (1 - lim[j] + 0.003)):
                    continue                                    # 停牌或一字跌停
                v = hold.pop(j) * op * (1 - slip)
                cash += v * (1 - comm - stamp)
                turnover += v / eq
            # 2) 买入：补足到 target_n 只
            slots = target_n - len(hold)
            if slots > 0:
                per = eq / target_n
                for j in top:
                    if slots <= 0:
                        break
                    if j in hold:
                        continue
                    op, pv = O[d, j], C[d - 1, j]
                    if not np.isfinite(op) or (np.isfinite(pv) and op >= pv * (1 + lim[j] - 0.003)):
                        continue                                # 停牌或开盘涨停
                    amt = min(per, cash / (1 + comm))
                    if amt <= eq * 0.002:
                        break
                    px = op * (1 + slip)
                    hold[j] = amt / px
                    cash -= amt * (1 + comm)
                    turnover += amt / eq
                    slots -= 1
            if record is not None:
                record[d] = list(hold)
        if p_day:
            for j in list(hold):
                if rng.random() < p_day:
                    hold[j] *= (1 - shock_loss)
        for j in hold:
            if np.isfinite(C[d, j]):
                last[j] = C[d, j]
        curve.append(cash + sum(sh * last[j] for j, sh in hold.items()))
    return np.array(curve), turnover


def stats(eq: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    return {"total": eq.iloc[-1] / eq.iloc[0] - 1, "cagr": (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1,
            "mdd": (eq / eq.cummax() - 1).min(), "sharpe": r.mean() / r.std() * np.sqrt(244) if r.std() > 0 else np.nan}


def seg(eq: pd.Series, lo, hi):
    e = eq[(eq.index >= pd.Timestamp(lo)) & (eq.index <= pd.Timestamp(hi))]
    return stats(e) if len(e) > 20 else {"total": np.nan, "cagr": np.nan, "mdd": np.nan, "sharpe": np.nan}


def main():
    t0 = time.time()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    df = store.load_daily("2016-01-01")
    w = strategy.to_wide(df)
    del df
    codes = list(w["close"].columns)
    dates = w["close"].index
    fac = store.read_meta("factors").set_index("code")["factor"].reindex(codes)
    uni = store.read_meta("universe").set_index("code")["name"]
    idx = store.read_meta("index").set_index("date")["close"].astype(float)
    idx.index = pd.to_datetime(idx.index)
    F, univ = build_factors(w, cfg, fac, uni, idx, store.read_meta("industry"), store.read_meta("shares").set_index("code"))
    # 额外过滤：解禁、连续 4 季亏损
    qfq = w["close"] / fac.values
    fund = fundpanel.build(dates, codes, qfq, cfg, live=False)
    univ = univ & ~fund["unlock_bad"].fillna(False) & ~(fund["loss_streak"] >= 4).fillna(False)
    print(f"因子与股票池 {time.time() - t0:.0f}s", flush=True)

    O, C, H = w["open"].values, w["close"].ffill().values, w["high"].values
    lim = np.array([sources.limit_pct(x, uni.get(x, "")) for x in codes])
    start_i = int(dates.searchsorted(pd.Timestamp(START)))
    wk = dates.to_period("W-FRI")
    is_last = np.r_[wk[1:] != wk[:-1], True]                     # 每周最后一个交易日
    rebal_i = [i for i in range(start_i - 1, len(dates) - 1) if is_last[i]]
    rows = dates[rebal_i]
    mkt = strategy.market_state(idx.reindex(dates).ffill(), cfg["market"]["weekly_ma"])["ok"].reindex(rows).values
    bc = cfg["backtest"]
    cpos = {c: k for k, c in enumerate(codes)}

    mo = dates.to_period("M")
    is_mlast = np.r_[mo[1:] != mo[:-1], True]
    rebal_m = [i for i in range(start_i - 1, len(dates) - 1) if is_mlast[i]]
    rows_m = dates[rebal_m]
    mkt_m = strategy.market_state(idx.reindex(dates).ffill(), cfg["market"]["weekly_ma"])["ok"].reindex(rows_m).values

    def run(name, use, N=20, buffer=2.0, weak_half=False, monthly=False):
        ri, rw, mk = (rebal_m, rows_m, mkt_m) if monthly else (rebal_i, rows, mkt)
        sc = composite(F, univ, rw, use)
        sc.columns = [cpos[c] for c in sc.columns]
        ex = np.where(mk, 1.0, 0.5) if weak_half else None
        eq, to = simulate(O, C, H, lim, sc, ri, N, buffer, bc, start_i, ex)
        e = pd.Series(eq, index=dates[start_i:])
        yrs = (e.index[-1] - e.index[0]).days / 365.25
        print(f"{name}: 总 {e.iloc[-1] - 1:+.1%}  {time.time() - t0:.0f}s", flush=True)
        return {"name": name, "eq": e, "all": stats(e), "train": seg(e, *TRAIN), "valid": seg(e, *VALID),
                "turnover": to / yrs}

    SLOW = {k: v for k, v in FACTORS.items() if "反转" not in k}          # 去掉换手太快的反转因子
    TB = {"20日换手率": -1, "账面市值比 BP（1/PB）": +1}
    runs = [
        run("3因子（低波动+低换手+低PB）持有20只", SLOW, N=20),
        run("3因子 持有10只", SLOW, N=10),
        run("3因子 持有30只", SLOW, N=30),
        run("3因子 持有20只 每月调仓", SLOW, N=20, monthly=True),
        run("3因子 持有20只 大盘弱势半仓", SLOW, N=20, weak_half=True),
        run("低换手+低PB 持有20只", TB, N=20),
        run("低换手+低PB 持有20只 每月调仓", TB, N=20, monthly=True),
        run("4因子（含反转）持有20只", FACTORS, N=20),
    ]
    for f, d in FACTORS.items():
        runs.append(run(f"只用 {f} 持有20只", {f: d}, N=20))

    # 基准
    def bench(series, name):
        s = series.reindex(dates[start_i:]).ffill()
        s = s / s.iloc[0]
        return {"name": name, "eq": s, "all": stats(s), "train": seg(s, *TRAIN), "valid": seg(s, *VALID), "turnover": np.nan}
    benches = [bench(idx, "沪深300")]
    csi = store.read_meta("index_csi1000")
    if not csi.empty:
        csi = csi.set_index(pd.to_datetime(csi["date"]))["close"].astype(float)
        benches.append(bench(csi, "中证1000"))
    # 股票池等权（每周再平衡，不计成本）
    r = pd.DataFrame(C, index=dates).pct_change()
    u = univ.shift(1).fillna(False).values
    ew = pd.Series(np.nanmean(np.where(u, r.values, np.nan), axis=1), index=dates).fillna(0)
    benches.append(bench((1 + ew).cumprod(), "股票池等权（不计成本）"))

    P = lambda x: "-" if x is None or not np.isfinite(x) else f"{x * 100:+.1f}%"  # noqa: E731
    L = ["# 每周调仓多因子组合", "",
         f"区间 {dates[start_i].date()} ~ {dates[-1].date()}。因子：20日波动率、20日换手率（越小越好），"
         "账面市值比 BP（越大越好），20日涨幅（短期反转，越小越好）。每个方案用其中几个，各取股票池内百分位后等权相加。",
         "股票池：非ST、上市满60天、20日均成交额≥3000万、流通市值≥10亿、30天内无大额解禁、非连续4季扣非亏损。",
         "每周（或每月）最后一个交易日收盘打分，下一个交易日开盘调仓，等权持有；已持有的只要还在前 2N 名就不卖。成本已扣。", "",
         "| 方案 | 全程总收益 | 年化 | 最大回撤 | 夏普 | 训练期年化 | 验证期年化 | 验证期回撤 | 年换手（倍） |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for x in runs + benches:
        a, t, v = x["all"], x["train"], x["valid"]
        to = "-" if not np.isfinite(x["turnover"]) else f"{x['turnover']:.1f}"
        L.append(f"| {x['name']} | {P(a['total'])} | {P(a['cagr'])} | {P(a['mdd'])} | {a['sharpe']:.2f} | "
                 f"{P(t['cagr'])} | {P(v['cagr'])} | {P(v['mdd'])} | {to} |")
    years = sorted(set(runs[0]["eq"].index.year))
    L += ["", "## 逐年收益", "", "| 方案 | " + " | ".join(map(str, years)) + " |", "| --- |" + " --- |" * len(years)]
    for x in [runs[0], runs[3], runs[5], runs[8 + 2]] + benches:
        y = x["eq"].groupby(x["eq"].index.year).last()
        prev = pd.concat([pd.Series([x["eq"].iloc[0]], index=[years[0] - 1]), y]).shift(1).iloc[1:]
        yr = (y / prev - 1)
        L.append(f"| {x['name']} | " + " | ".join(P(yr.get(yy)) for yy in years) + " |")
    L += ["", "## 局限", "",
          "- 股票池不含已退市股（小盘、冷门股受影响最大，结果偏乐观）；行业、股本用现在的数据近似。",
          "- 财务数据按法定披露截止日使用。滑点按 0.1% 估计，小盘股实际冲击成本可能更高。",
          f"- 用时 {time.time() - t0:.0f} 秒。"]
    out = ROOT / "reports" / "factor_portfolio.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    js = {"dates": [d.strftime("%Y-%m-%d") for d in runs[0]["eq"].index],
          "series": {x["name"]: [round(float(v), 4) for v in x["eq"].values] for x in runs + benches},
          "table": [{"name": x["name"], **{f"{p}_{k}": (float(x[p][k]) if np.isfinite(x[p][k]) else None)
                                           for p in ("all", "train", "valid") for k in ("total", "cagr", "mdd", "sharpe")},
                     "turnover": float(x["turnover"]) if np.isfinite(x["turnover"]) else None} for x in runs + benches]}
    out.with_suffix(".json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
