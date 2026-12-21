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


def simulate_trades(sig_idx, codes, arrays, lim, ex, bc, dates):
    """逐笔模拟。sig_idx: (行号, 列号, 分数) 列表；ex: 卖出规则；bc: 成本参数。返回交易记录列表。

    卖出规则 ex 的键：atr_mult（止损/移动止损倍数）、death_cross（MACD 死叉卖）、
    weekly_rsi_overbought（周RSI≥此值卖）、time_stop_days/time_stop_atr（时间止损）、
    take_profit_atr（盘中触及 买入价+N×ATR 止盈）、rsi_exit（日RSI≥此值卖）、max_hold（最多持有天数）。
    """
    O, H, L, C, ATR, DEATH, WRSI, RSI = arrays
    mult = ex["atr_mult"]
    tdays, tatr = ex.get("time_stop_days"), ex.get("time_stop_atr", 1.0)
    wob, use_death = ex.get("weekly_rsi_overbought"), ex.get("death_cross", True)
    tp, rsix, maxh = ex.get("take_profit_atr"), ex.get("rsi_exit"), ex.get("max_hold")
    slip, comm, stamp = bc["slippage"], bc["commission"], bc["stamp_tax"]
    n = C.shape[0]
    trades = []
    for t, j, score in sig_idx:
        e = t + 1                                           # 下一个有成交的交易日开盘买入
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
        target = entry + tp * atr0 if tp else None
        hi = C[e, j]
        exit_px, exit_i, reason = None, None, None
        pending = None                                      # 收盘出的卖出信号，次日开盘执行
        last_c = C[e, j]
        held = 0
        d = e
        while True:
            if d > e:
                if np.isnan(O[d, j]):                       # 停牌
                    d += 1
                    if d >= n:
                        break
                    continue
                held += 1
                limit_down = H[d, j] <= last_c * (1 - lim[j] + 0.003)  # 一字跌停卖不出
                if not limit_down:
                    if pending:
                        exit_px, exit_i, reason = O[d, j], d, pending
                        break
                    if O[d, j] <= stop:
                        exit_px, exit_i, reason = O[d, j], d, "止损(跳空)"
                        break
                    if L[d, j] <= stop:                     # 同一天既到止损又到止盈：保守按止损
                        exit_px, exit_i, reason = stop, d, "止损"
                        break
                    if target is not None and H[d, j] >= target:
                        exit_px, exit_i, reason = max(O[d, j], target), d, "止盈"
                        break
                last_c = C[d, j]
            c = C[d, j]                                     # 收盘后
            hi = max(hi, c)
            if ATR[d, j] > 0:
                stop = max(stop, hi - mult * ATR[d, j])
            if pending is None:
                if use_death and DEATH[d, j]:
                    pending = "MACD死叉"
                elif wob and WRSI[d, j] >= wob:
                    pending = "周RSI超买"
                elif rsix and RSI[d, j] >= rsix:
                    pending = "RSI止盈"
                elif tdays and held >= tdays and c - entry < tatr * atr0:
                    pending = "时间止损"
                elif maxh and held >= maxh:
                    pending = "到期"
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


STRATS = {"O": "原规则"}


def strategy_keys(cfg: dict) -> list[str]:
    # 带仓位管理（position）的标准用 scripts/account_backtest.py 单独回测
    return ["O"] + [k for k, v in cfg.get("strategies", {}).items() if "position" not in v]


def strategy_name(cfg: dict, k: str) -> str:
    return "原规则" if k == "O" else f"{k} {cfg['strategies'][k]['name']}"


def exit_cfg(cfg: dict, k: str) -> dict:
    return cfg["exit"] if k == "O" else cfg["strategies"][k]["exit"]


def portfolio(trades: pd.DataFrame, closes: dict, dates, max_pos: int, start_i: int,
              order: str = "random", seed: int = 0):
    """模拟最多 max_pos 只持仓的组合（每日按收盘价盯市）。同一天信号多于空位时：
    order="random" 随机挑（默认，避免排序方式影响结论）；order="score" 按总分优先。"""
    rng = np.random.default_rng(seed)
    if trades.empty:
        curve = pd.DataFrame({"date": dates[start_i:], "equity": 1.0, "n": 0}).set_index("date")
        return curve, trades.iloc[0:0]
    E = trades["entry_i"].to_numpy()
    X = trades["exit_i"].to_numpy()
    R = trades["ret"].to_numpy()
    P0 = trades["entry"].to_numpy()
    J = trades["j"].to_numpy()
    sc = trades["score"].to_numpy()
    key = rng.random(len(trades)) if order == "random" else -sc + rng.random(len(trades)) * 1e-3
    by_entry = {}
    for k in np.argsort(key, kind="stable"):
        by_entry.setdefault(E[k], []).append(k)
    cash = 1.0
    pos = []            # [行号, 资金, 最新价]
    curve = []
    taken = []
    for i in range(start_i, len(dates)):
        keep = []
        for p in pos:                                   # 1) 今天卖出的（按卖出价结算）
            if X[p[0]] == i:
                cash += p[1] * (1 + R[p[0]])
            else:
                keep.append(p)
        pos = keep
        if i in by_entry and len(pos) < max_pos:        # 2) 今天开盘买入的
            mtm = cash + sum(p[1] * p[2] / P0[p[0]] for p in pos)
            for k in by_entry[i][: max_pos - len(pos)]:
                alloc = min(mtm / max_pos, cash)
                if alloc <= 0:
                    break
                cash -= alloc
                pos.append([k, alloc, P0[k]])
                taken.append(k)
        for p in pos:                                   # 3) 收盘盯市
            c = closes[J[p[0]]][i]
            if not np.isnan(c):
                p[2] = c
        curve.append((dates[i], cash + sum(p[1] * p[2] / P0[p[0]] for p in pos), len(pos)))
    return pd.DataFrame(curve, columns=["date", "equity", "n"]).set_index("date"), trades.iloc[taken]


def portfolio_mc(trades, closes, dates, max_pos, start_i, runs: int = 10):
    """随机挑选跑 runs 次，返回 (年化中位数那一次的曲线, 那一次的成交, 各次统计列表)。"""
    res = []
    for sd in range(runs):
        cv, tk = portfolio(trades, closes, dates, max_pos, start_i, "random", sd)
        res.append((stats_curve(cv["equity"]), cv, tk))
    res.sort(key=lambda x: x[0]["年化"] if np.isfinite(x[0]["年化"]) else -9)
    mid = res[len(res) // 2]
    return mid[1], mid[2], [x[0] for x in res]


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


def gen_trades(ctx: dict, cfg: dict, start_i: int, chunk: int = 800, verbose: bool = True, which: str = "O"):
    """按参数 cfg 生成某套标准（which：O 原规则 / A / B / C）的全部信号并逐笔模拟。返回 (trades, closes)。"""
    buy_key = "buy" if which == "O" else f"buy_{which}"
    ex = exit_cfg(cfg, which)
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
        buy = res[buy_key].values
        ti, ji = np.nonzero(buy)
        keep = ti >= start_i
        sig = [(t, j, int(res["score"].values[t, j])) for t, j in zip(ti[keep], ji[keep])]
        arrays = (sub["open"].values, sub["high"].values, sub["low"].values, sub["close"].values,
                  res["atr"].values, res["death"].values, res["wrsi"].values, res["rsi"].values)
        lim = np.array([sources.limit_pct(c, names.get(c, "")) for c in cc])
        trs = simulate_trades(sig, cc, arrays, lim, ex, cfg["backtest"], dates)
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


TRAIN = ("2017-01-01", "2022-12-31")
VALID = ("2023-01-01", "2099-12-31")


def period_stats(trades, closes, ctx, cfg, lo, hi) -> dict:
    """某段时间内（按信号日）的逐笔统计 + 组合A/B年化与回撤。"""
    dates = ctx["dates"]
    t = trades[(trades["signal"] >= pd.Timestamp(lo)) & (trades["signal"] <= pd.Timestamp(hi))]
    st = trade_stats(t)
    out = {"n": int(st.get("交易数", 0)), "win": st.get("胜率"), "avg": st.get("平均收益"),
           "pf": st.get("盈亏比(总盈/总亏)"),
           "day_avg": float(t.groupby("signal")["ret"].mean().mean()) if len(t) else np.nan,
           "days": int(t["signal"].nunique()) if len(t) else 0}
    i0 = int(dates.searchsorted(pd.Timestamp(lo)))
    i1 = int(dates.searchsorted(pd.Timestamp(hi), side="right")) - 1
    mp = cfg["backtest"]["max_positions"]
    for tag, tt in [("A", t), ("B", t[t["mkt_ok"]])]:
        if tt.empty:
            out[f"cagr_{tag}"], out[f"mdd_{tag}"] = 0.0, 0.0
            continue
        cs, ms = [], []
        for sd in range(5):
            curve, _ = portfolio(tt, closes, dates, mp, i0, "random", sd)
            sc = stats_curve(curve["equity"].iloc[: i1 - i0 + 1])
            cs.append(sc["年化"])
            ms.append(sc["最大回撤"])
        out[f"cagr_{tag}"], out[f"mdd_{tag}"] = float(np.median(cs)), float(np.median(ms))
    return out


def r4(x, nd=4):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), nd)


def yearly(eq: pd.Series) -> dict:
    y = eq.groupby(eq.index.year).last()
    prev = pd.concat([pd.Series([eq.iloc[0]], index=[y.index[0] - 1]), y]).shift(1).iloc[1:]
    return {int(k): r4(v) for k, v in (y / prev - 1).items()}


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
    dates, idx_close = ctx["dates"], ctx["idx_close"]
    start_i = int(dates.searchsorted(start))
    mp = cfg["backtest"]["max_positions"]
    bench = idx_close.reindex(dates[start_i:]).ffill()
    bench = bench / bench.iloc[0]

    results, all_trades = [], []
    for k in strategy_keys(cfg):
        name = strategy_name(cfg, k)
        trades, closes = gen_trades(ctx, cfg, start_i, args.chunk, verbose=False, which=k)
        cA, tA, mcA = portfolio_mc(trades, closes, dates, mp, start_i)
        cB, tB, mcB = portfolio_mc(trades[trades["mkt_ok"]], closes, dates, mp, start_i)
        res = {"key": k, "name": name, "trades": trades, "cA": cA, "cB": cB, "nA": len(tA), "nB": len(tB),
               "rangeB": (min(x["总收益"] for x in mcB), max(x["总收益"] for x in mcB)),
               "train": period_stats(trades, closes, ctx, cfg, *TRAIN),
               "valid": period_stats(trades, closes, ctx, cfg, *VALID)}
        results.append(res)
        tt = trades.drop(columns=["j", "entry_i", "exit_i"]).copy()
        tt.insert(0, "strategy", name)
        all_trades.append(tt)
        print(f"{name}: {len(trades)} 笔, 用时 {time.time() - t0:.0f}s", flush=True)

    P = lambda x, nd=2: fmtv("", x) if nd == 2 else ("-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x * 100:.{nd}f}%")  # noqa: E731
    L = [f"# 回测报告 {dates[start_i].date()} ~ {dates[-1].date()}", "",
         f"股票池 {len(ctx['codes'])} 只（今天的上市公司，不含已退市股，结果偏乐观）。参数见 `config.yaml`。",
         "组合：最多同时持有 %d 只，每只用开仓时总资产的 1/%d；同一天信号多于空位时随机挑，跑 10 次取年化中位数。"
         "A = 不看大盘；B = 只在沪深300强势时开仓。" % (mp, mp), "",
         "## 组合表现", "",
         "| 标准 | 组合A总收益 | 组合A年化 | 组合A最大回撤 | 组合B总收益 | 组合B年化 | 组合B最大回撤 | 组合B夏普 | 组合B交易数 | 组合B总收益范围（10次） |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        a, b = stats_curve(r["cA"]["equity"]), stats_curve(r["cB"]["equity"])
        L.append(f"| {r['name']} | {P(a['总收益'])} | {P(a['年化'])} | {P(a['最大回撤'])} | {P(b['总收益'])} | "
                 f"{P(b['年化'])} | {P(b['最大回撤'])} | {fmtv('夏普', b['夏普'])} | {r['nB']} | "
                 f"{P(r['rangeB'][0])} ~ {P(r['rangeB'][1])} |")
    sb = stats_curve(bench)
    L.append(f"| 沪深300 买入持有 | {P(sb['总收益'])} | {P(sb['年化'])} | {P(sb['最大回撤'])} | | | | | | |")
    L += ["", f"## 训练期（{TRAIN[0]}~{TRAIN[1]}）与验证期（{VALID[0]}~）逐笔", "",
          "\"按天平均\"：先算每个信号日所有信号的平均收益，再对这些天取平均，避免大跌后反弹日几百个信号扎堆把平均拉高。", "",
          "| 标准 | 训练笔数 | 胜率 | 平均每笔 | 按天平均 | 盈亏比 | 验证笔数 | 胜率 | 平均每笔 | 按天平均 | 盈亏比 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        t, v = r["train"], r["valid"]
        L.append(f"| {r['name']} | {t['n']} | {P(t['win'], 1)} | {P(t['avg'])} | {P(t['day_avg'])} | "
                 f"{fmtv('盈亏比(总盈/总亏)', t['pf'])} | {v['n']} | {P(v['win'], 1)} | {P(v['avg'])} | {P(v['day_avg'])} | "
                 f"{fmtv('盈亏比(总盈/总亏)', v['pf'])} |")
    L += ["", "## 组合B 逐年收益", "", "| 年份 | " + " | ".join(r["name"] for r in results) + " | 沪深300 |",
          "| --- |" + " --- |" * (len(results) + 1)]
    ys = [yearly(r["cB"]["equity"]) for r in results]
    yi = yearly(bench)
    for y in yi:
        L.append(f"| {y} | " + " | ".join(P(x.get(y)) for x in ys) + f" | {P(yi[y])} |")
    for r in results:
        tr = r["trades"]
        L += ["", f"## {r['name']}", "", kv_table(trade_stats(tr)), "| 卖出原因 | 次数 | 平均收益 |", "| --- | --- | --- |"]
        for k2, g in tr.groupby("reason"):
            L.append(f"| {k2} | {len(g)} | {P(g['ret'].mean())} |")
    L += ["", "## 说明", "",
          "- 成交：信号次日开盘买入（开盘涨停跳过），T+1，止损/止盈触及按该价卖出（同一天都触及按止损算），一字跌停顺延。",
          "- 成本：佣金 0.025%×2，印花税 0.05%，滑点 0.1%×2。基本面按法定披露截止日使用。",
          "- 回测不含融资余额、资金流、质押、股东户数（没有历史数据）。",
          f"- 用时 {time.time() - t0:.0f} 秒。"]
    text = "\n".join(L) + "\n"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    pd.concat(all_trades).to_csv(out.with_suffix(".trades.csv"), index=False, encoding="utf-8-sig")
    eq = pd.DataFrame({f"{r['key']}_{t}": r[f"c{t}"]["equity"] for r in results for t in "AB"})
    eq["I"] = bench
    eq.to_csv(out.with_suffix(".equity.csv"), encoding="utf-8-sig")

    def grp(tr, by, label=lambda k: str(k)):
        res = []
        for k2, g in tr.groupby(by):
            st = trade_stats(g)
            res.append({"k": label(k2), "n": st["交易数"], "win": r4(st["胜率"]), "avg": r4(st["平均收益"])})
        return res
    js = {"period": [str(dates[start_i].date()), str(dates[-1].date())], "max_positions": mp,
          "train": TRAIN, "valid": [VALID[0], str(dates[-1].date())],
          "bench": {"summary": {k: r4(v) for k, v in sb.items()}, "yearly": yi},
          "equity_dates": [d.strftime("%Y-%m-%d") for d in eq.index], "bench_equity": [r4(x) for x in bench.values],
          "strategies": []}
    for r, yB in zip(results, ys):
        tr = r["trades"]
        js["strategies"].append({
            "key": r["key"], "name": r["name"],
            "summary": {t: {**{k: r4(v) for k, v in stats_curve(r[f"c{t}"]["equity"]).items()}, "trades": r[f"n{t}"]}
                        for t in "AB"},
            "train": {k: r4(v) if isinstance(v, float) else v for k, v in r["train"].items()},
            "valid": {k: r4(v) if isinstance(v, float) else v for k, v in r["valid"].items()},
            "trade_stats": {k: r4(v) for k, v in trade_stats(tr).items()},
            "yearly_B": yB, "by_reason": grp(tr, "reason"), "by_score": grp(tr, "score"),
            "by_market": grp(tr, "mkt_ok", lambda k: "强势" if k else "弱势"),
            "by_year": grp(tr, pd.to_datetime(tr["signal"]).dt.year),
            "equity_A": [r4(x) for x in r["cA"]["equity"].values], "equity_B": [r4(x) for x in r["cB"]["equity"].values],
        })
    out.with_suffix(".json").write_text(json.dumps(js, ensure_ascii=False, default=float), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
