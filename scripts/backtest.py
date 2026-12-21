"""用本地历史数据回测选股规则（规则与 scripts/run.py 完全相同，来自 screener/strategy.py）。

成交假设：
  - 信号日收盘后确认，第二天开盘价买入；开盘就涨停买不进，跳过。
  - T+1：买入当天不能卖。
  - 止损：初始 = 买入价 - 2×ATR；之后每天收盘上移到 最高收盘 - 2×ATR（只升不降）。
    盘中最低价触及止损就按止损价卖出；跳空低开到止损下方按开盘价卖出；一字跌停卖不出，顺延。
  - 收盘出现 MACD 死叉、周RSI ≥ 70、或持有满 10 天涨幅不到 1×ATR（时间止损），第二天开盘卖出。
  - 成本：佣金 0.025%×2、印花税 0.05%（卖出）、滑点 0.1%×2。
  - 组合：最多同时持有 10 只，每只用开仓时总资产的 1/10；同一天信号多于空位时按总分优先。

局限：股票池是今天的上市公司（已退市的没有数据，结果会偏乐观）；ST 用的是现在的名字；
      融资余额和资金流没有历史数据，回测不计这两项分。

用法：
    python scripts/backtest.py                       # 用 config.yaml 的参数
    python scripts/backtest.py --start 2020-01-01 --end 2024-12-31
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from screener import fundpanel, sources, store, strategy  # noqa: E402


def simulate_trades(sig_idx, codes, arrays, lim, cfg, dates):
    """逐笔模拟。sig_idx: (行号, 列号, 分数) 列表；返回交易记录列表。"""
    O, H, L, C, ATR, DEATH, WRSI = arrays
    xc, bc = cfg["exit"], cfg["backtest"]
    mult, tdays, tatr, wob = xc["atr_mult"], xc["time_stop_days"], xc["time_stop_atr"], xc["weekly_rsi_overbought"]
    slip, comm, stamp = bc["slippage"], bc["commission"], bc["stamp_tax"]
    n = C.shape[0]
    trades = []
    for t, j, score in sig_idx:
        # 下一个有成交的交易日买入
        e = t + 1
        while e < n and np.isnan(O[e, j]):
            e += 1
        if e >= n:
            continue
        prev_c = C[t, j]
        if O[e, j] >= prev_c * (1 + lim[j] - 0.003):      # 开盘涨停买不进
            continue
        entry = O[e, j] * (1 + slip)
        atr0 = ATR[t, j]
        if not atr0 > 0:
            continue
        stop = entry - mult * atr0
        hi = C[e, j]
        exit_px, exit_i, reason = None, None, None
        pending = None                                      # 收盘出的卖出信号，次日开盘执行
        last_c = C[e, j]
        held = 0
        d = e
        # 买入当天收盘也可能出卖出信号（次日执行）
        while True:
            if d > e:
                if np.isnan(O[d, j]):                       # 停牌
                    d += 1
                    if d >= n:
                        break
                    continue
                held += 1
                limit_down = H[d, j] <= last_c * (1 - lim[j] + 0.003)  # 一字跌停
                if not limit_down:
                    if pending:
                        exit_px, exit_i, reason = O[d, j], d, pending
                        break
                    if O[d, j] <= stop:
                        exit_px, exit_i, reason = O[d, j], d, "止损(跳空)"
                        break
                    if L[d, j] <= stop:
                        exit_px, exit_i, reason = stop, d, "止损"
                        break
                last_c = C[d, j]
            # 收盘后
            c = C[d, j]
            hi = max(hi, c)
            if ATR[d, j] > 0:
                stop = max(stop, hi - mult * ATR[d, j])
            if pending is None:
                if DEATH[d, j]:
                    pending = "MACD死叉"
                elif WRSI[d, j] >= wob:
                    pending = "周RSI超买"
                elif held >= tdays and c - entry < tatr * atr0:
                    pending = "时间止损"
            d += 1
            if d >= n:
                break
        if exit_px is None:                                 # 数据结束，按最后收盘价计
            exit_i = n - 1
            while np.isnan(C[exit_i, j]):
                exit_i -= 1
            exit_px, reason = C[exit_i, j], "未平仓"
        net = exit_px * (1 - slip) * (1 - comm - stamp) / (entry * (1 + comm)) - 1
        trades.append({
            "code": codes[j], "signal": dates[t], "entry_i": e, "exit_i": exit_i,
            "entry_date": dates[e], "exit_date": dates[exit_i], "entry": entry,
            "exit": exit_px, "ret": net, "hold": held, "reason": reason, "score": score, "j": j,
        })
    return trades


def portfolio(trades: pd.DataFrame, closes: dict, dates, max_pos: int, start_i: int):
    """按信号日排序、分数优先，模拟最多 max_pos 只持仓的组合（每日按收盘价盯市）。"""
    by_entry = {i: g.sort_values("score", ascending=False) for i, g in trades.groupby("entry_i")}
    equity = 1.0
    cash = 1.0
    pos = []            # dict(trade, alloc)
    curve = []
    taken = []
    for i in range(start_i, len(dates)):
        # 1) 今天卖出的（按卖出价结算）
        keep = []
        for p in pos:
            tr = p["t"]
            if tr["exit_i"] == i:
                cash += p["alloc"] * (1 + tr["ret"])
            else:
                keep.append(p)
        pos = keep
        # 2) 今天开盘买入的
        if i in by_entry:
            free = max_pos - len(pos)
            if free > 0:
                mtm = cash + sum(p["alloc"] * p["last"] / p["t"]["entry"] for p in pos)
                for _, tr in by_entry[i].head(free).iterrows():
                    alloc = min(mtm / max_pos, cash)
                    if alloc <= 0:
                        break
                    cash -= alloc
                    pos.append({"t": tr, "alloc": alloc, "last": tr["entry"]})
                    taken.append(tr)
        # 3) 收盘盯市
        for p in pos:
            c = closes[p["t"]["j"]][i]
            if not np.isnan(c):
                p["last"] = c
        equity = cash + sum(p["alloc"] * p["last"] / p["t"]["entry"] for p in pos)
        curve.append((dates[i], equity, len(pos)))
    return pd.DataFrame(curve, columns=["date", "equity", "n"]).set_index("date"), pd.DataFrame(taken)


def stats_curve(eq: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = eq.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
    dd = (eq / eq.cummax() - 1).min()
    sharpe = r.mean() / r.std() * np.sqrt(244) if r.std() > 0 else np.nan
    return {"总收益": eq.iloc[-1] - 1, "年化": cagr, "最大回撤": dd, "夏普": sharpe}


def trade_stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"交易数": 0}
    win = t[t["ret"] > 0]
    loss = t[t["ret"] <= 0]
    pf = win["ret"].sum() / -loss["ret"].sum() if len(loss) and loss["ret"].sum() < 0 else np.nan
    return {"交易数": len(t), "胜率": len(win) / len(t), "平均收益": t["ret"].mean(),
            "中位数": t["ret"].median(), "平均盈利": win["ret"].mean() if len(win) else np.nan,
            "平均亏损": loss["ret"].mean() if len(loss) else np.nan, "盈亏比(总盈/总亏)": pf,
            "平均持有天数": t["hold"].mean()}


def fmtv(k, v):
    if isinstance(v, (int, np.integer)):
        return str(v)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if k in ("夏普", "盈亏比(总盈/总亏)", "平均持有天数"):
        return f"{v:.2f}"
    return f"{v * 100:.2f}%"


def kv_table(d: dict) -> str:
    return "| 指标 | 数值 |\n| --- | --- |\n" + "\n".join(f"| {k} | {fmtv(k, v)} |" for k, v in d.items()) + "\n"


def prepare(cfg: dict, start: pd.Timestamp, end: pd.Timestamp | None = None, with_fund: bool = True) -> dict:
    """读数据、算好与参数无关的东西（行业排名、相对强度、基本面面板），给多组参数共用。"""
    t0 = time.time()
    df = store.load_daily(start - pd.Timedelta(days=400))
    if end is not None:
        df = df[df["date"] <= end]
    w = strategy.to_wide(df)
    del df
    dates = w["close"].index
    codes = list(w["close"].columns)
    uni = store.read_meta("universe")
    names = uni.set_index("code")["name"]
    factor = store.read_meta("factors").set_index("code")["factor"]
    idx_close = store.read_meta("index").set_index("date")["close"].astype(float)
    idx_close.index = pd.to_datetime(idx_close.index)
    industry = store.read_meta("industry")
    ind_map = industry.set_index("code")["industry"] if not industry.empty else pd.Series(dtype=str)
    cf = w["close"].ffill()
    ind_rank = strategy.industry_rank(cf / cf.shift(20) - 1, ind_map)
    del cf
    rsr = strategy.rs_rank(w["close"], cfg.get("strength", {}).get("rs_days", 120))
    fund = {}
    if with_fund:
        qfq = w["close"] / factor.reindex(codes).values
        fund = fundpanel.build(dates, codes, qfq, cfg, live=False)
    mkt = strategy.market_state(idx_close.reindex(dates).ffill(), cfg["market"]["weekly_ma"])["ok"]
    print(f"数据 {dates[0].date()}~{dates[-1].date()}，{len(codes)} 只，准备用时 {time.time() - t0:.0f}s", flush=True)
    return dict(w=w, dates=dates, codes=codes, names=names, factor=factor, idx_close=idx_close,
                ind_rank=ind_rank, rsr=rsr, fund=fund, mkt=mkt)


def gen_trades(ctx: dict, cfg: dict, start_i: int, chunk: int = 800, verbose: bool = True):
    """按参数 cfg 生成全部信号并逐笔模拟。返回 (trades, closes)。"""
    w, dates, codes, names = ctx["w"], ctx["dates"], ctx["codes"], ctx["names"]
    t0 = time.time()
    all_trades = []
    closes = {}
    for k in range(0, len(codes), chunk):
        cc = codes[k:k + chunk]
        sub = {f: w[f][cc] for f in w}
        fund = {key: v[cc] for key, v in ctx["fund"].items()}
        res = strategy.compute(sub, names=names, factor=ctx["factor"], idx_close=ctx["idx_close"], cfg=cfg,
                               ind_rank=ctx["ind_rank"][cc], rs_rank=ctx["rsr"][cc], fund=fund)
        buy = res["buy"].values
        ti, ji = np.nonzero(buy)
        keep = ti >= start_i
        sig = [(t, j, int(res["score"].values[t, j])) for t, j in zip(ti[keep], ji[keep])]
        arrays = (sub["open"].values, sub["high"].values, sub["low"].values, sub["close"].values,
                  res["atr"].values, res["death"].values, res["wrsi"].values)
        lim = np.array([sources.limit_pct(c, names.get(c, "")) for c in cc])
        trs = simulate_trades(sig, cc, arrays, lim, cfg, dates)
        for tr in trs:
            tr["j"] = k + tr["j"]
        all_trades.extend(trs)
        for j, c in enumerate(cc):
            closes[k + j] = sub["close"].values[:, j]
        if verbose:
            print(f"  {min(k + chunk, len(codes))}/{len(codes)}  信号 {len(sig)}  {time.time() - t0:.0f}s", flush=True)
    trades = pd.DataFrame(all_trades, columns=["code", "signal", "entry_i", "exit_i", "entry_date", "exit_date",
                                               "entry", "exit", "ret", "hold", "reason", "score", "j"])
    trades["mkt_ok"] = trades["signal"].map(ctx["mkt"]).fillna(False).astype(bool)
    return trades, closes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--chunk", type=int, default=800)
    ap.add_argument("--out", default=str(ROOT / "reports" / "backtest.md"))
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    start = pd.Timestamp(args.start or cfg["backtest"]["start"])
    end = pd.Timestamp(args.end) if args.end else None
    t0 = time.time()
    ctx = prepare(cfg, start, end)
    dates, codes, idx_close = ctx["dates"], ctx["codes"], ctx["idx_close"]
    start_i = int(dates.searchsorted(start))
    trades, closes = gen_trades(ctx, cfg, start_i, args.chunk)
    mp = cfg["backtest"]["max_positions"]
    curve_a, taken_a = portfolio(trades, closes, dates, mp, start_i)
    curve_b, taken_b = portfolio(trades[trades["mkt_ok"]], closes, dates, mp, start_i)
    bench = idx_close.reindex(dates[start_i:]).ffill()
    bench = bench / bench.iloc[0]

    lines = [f"# 回测报告 {dates[start_i].date()} ~ {dates[-1].date()}", "",
             f"股票池 {len(codes)} 只（今天的上市公司，不含已退市股，结果偏乐观）。参数见 `config.yaml`。", ""]
    lines += ["## 组合表现（最多持有 %d 只）" % mp, "",
              "| 方案 | 总收益 | 年化 | 最大回撤 | 夏普 | 实际交易数 |", "| --- | --- | --- | --- | --- | --- |"]
    for nm, cv, tk in [("A 不看大盘", curve_a, taken_a), ("B 只在沪深300强势时开仓", curve_b, taken_b),
                       ("沪深300 买入持有", bench.to_frame("equity"), None)]:
        s = stats_curve(cv["equity"])
        lines.append(f"| {nm} | {fmtv('', s['总收益'])} | {fmtv('', s['年化'])} | {fmtv('', s['最大回撤'])} | "
                     f"{fmtv('夏普', s['夏普'])} | {len(tk) if tk is not None else '-'} |")
    lines += ["", "## 逐年收益", "", "| 年份 | A 不看大盘 | B 大盘过滤 | 沪深300 |", "| --- | --- | --- | --- |"]
    ya = curve_a["equity"].groupby(curve_a.index.year).last().pct_change()
    ya.iloc[0] = curve_a["equity"].groupby(curve_a.index.year).last().iloc[0] - 1
    yb = curve_b["equity"].groupby(curve_b.index.year).last().pct_change()
    yb.iloc[0] = curve_b["equity"].groupby(curve_b.index.year).last().iloc[0] - 1
    yi = bench.groupby(bench.index.year).last().pct_change()
    yi.iloc[0] = bench.groupby(bench.index.year).last().iloc[0] - 1
    for y in ya.index:
        lines.append(f"| {y} | {fmtv('', ya[y])} | {fmtv('', yb.get(y))} | {fmtv('', yi.get(y))} |")
    lines += ["", "## 全部信号逐笔统计（不受持仓数限制）", "", kv_table(trade_stats(trades))]
    lines += ["### 按总分", "", "| 总分 | 交易数 | 胜率 | 平均收益 |", "| --- | --- | --- | --- |"]
    for s, g in trades.groupby("score"):
        st = trade_stats(g)
        lines.append(f"| {s} | {st['交易数']} | {fmtv('', st['胜率'])} | {fmtv('', st['平均收益'])} |")
    lines += ["", "### 按大盘环境", "", "| 大盘 | 交易数 | 胜率 | 平均收益 |", "| --- | --- | --- | --- |"]
    for s, g in trades.groupby("mkt_ok"):
        st = trade_stats(g)
        lines.append(f"| {'强势' if s else '弱势'} | {st['交易数']} | {fmtv('', st['胜率'])} | {fmtv('', st['平均收益'])} |")
    lines += ["", "### 卖出原因", "", "| 原因 | 次数 | 平均收益 |", "| --- | --- | --- |"]
    for s, g in trades.groupby("reason"):
        lines.append(f"| {s} | {len(g)} | {fmtv('', g['ret'].mean())} |")
    lines += ["", "### 按年份（逐笔）", "", "| 年份 | 交易数 | 胜率 | 平均收益 |", "| --- | --- | --- | --- |"]
    for y, g in trades.groupby(pd.to_datetime(trades["signal"]).dt.year):
        st = trade_stats(g)
        lines.append(f"| {y} | {st['交易数']} | {fmtv('', st['胜率'])} | {fmtv('', st['平均收益'])} |")
    lines += ["", "## 说明", "",
              "- 成交：信号次日开盘买入（开盘涨停跳过），T+1，止损触及按止损价卖出，一字跌停顺延。",
              "- 成本：佣金 0.025%×2，印花税 0.05%，滑点 0.1%×2。",
              "- 回测不含融资余额、资金流加分（没有历史数据）。",
              f"- 用时 {time.time() - t0:.0f} 秒。"]
    text = "\n".join(lines) + "\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    trades.drop(columns=["j", "entry_i", "exit_i"]).to_csv(Path(args.out).with_suffix(".trades.csv"),
                                                           index=False, encoding="utf-8-sig")
    curve_a.join(curve_b, rsuffix="_mkt").to_csv(Path(args.out).with_suffix(".equity.csv"), encoding="utf-8-sig")

    # 仪表盘用的数据
    def r(x, nd=4):
        return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), nd)

    def grp(by, label=lambda k: str(k)):
        out = []
        for k, g in trades.groupby(by):
            st = trade_stats(g)
            out.append({"k": label(k), "n": st["交易数"], "win": r(st["胜率"]), "avg": r(st["平均收益"])})
        return out

    eq = pd.DataFrame({"A": curve_a["equity"], "B": curve_b["equity"], "I": bench}).dropna()
    js = {
        "period": [str(dates[start_i].date()), str(dates[-1].date())], "max_positions": mp,
        "summary": [{"name": nm, **{k: r(v) for k, v in stats_curve(cv).items()},
                     "trades": len(tk) if tk is not None else None}
                    for nm, cv, tk in [("A 不看大盘", curve_a["equity"], taken_a),
                                       ("B 大盘过滤", curve_b["equity"], taken_b),
                                       ("沪深300", bench, None)]],
        "trade_stats": {k: r(v) for k, v in trade_stats(trades).items()},
        "by_score": grp("score"), "by_market": grp("mkt_ok", lambda k: "强势" if k else "弱势"),
        "by_reason": grp("reason"), "by_year": grp(pd.to_datetime(trades["signal"]).dt.year),
        "equity": [[d.strftime("%Y-%m-%d"), r(a), r(b), r(i)] for d, (a, b, i) in eq.iterrows()],
    }
    Path(args.out).with_suffix(".json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
