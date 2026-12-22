"""回测：原规则和标准 A / B / C（现行规则，来自 config.yaml、screener/strategy.py、screener/abc_rules.py，和实盘同一份代码）。

所有标准用同样的卖法和账户，方便比较"选股"的好坏（和纸上账户一致）：
  - 收盘出信号，第二天开盘买；开盘涨停买不进，一字跌停卖不出，停牌顺延。
  - 5 只等权；信号多于空位时，在当天优先的前几只里随机挑，跑多次取中位数。
  - 收盘涨 20% 或持有满 60 个交易日，第二天开盘卖；不设止损。
  - 成本：佣金 0.025%×2、印花税 0.05%（卖出）、滑点 0.1%×2。
同时测：去掉每一个条件会怎样；从旧规则一步步改到新规则，每一步的变化。
结果：reports/backtest.json（网页"测试"板块、每日报告都读它）、reports/backtest.md、reports/backtest.equity.csv。

局限：股票池是今天的上市公司（已退市的没有数据，结果偏乐观）；ST 用的是现在的名字。

    python scripts/backtest.py                       # 用 config.yaml 的参数
    python scripts/backtest.py --start 2020-01-01 --end 2024-12-31
本文件里的 prepare、gen_trades、simulate_trades、portfolio 等也给其他研究脚本用。
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp_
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
    take_profit（收盘涨幅达到就次日卖）、take_profit_atr（盘中触及 买入价+N×ATR 止盈）、rsi_exit（日RSI≥此值卖）、max_hold（最多持有天数）。
    """
    O, H, L, C, ATR, DEATH, WRSI, RSI = arrays
    mult = ex.get("atr_mult")                              # 没有 = 不设止损
    tpc = ex.get("take_profit")                             # 收盘涨幅 ≥ 此值，次日开盘卖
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
        if mult and not atr0 > 0:
            continue
        stop = entry - mult * atr0 if mult else -np.inf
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
            if mult and ATR[d, j] > 0:
                stop = max(stop, hi - mult * ATR[d, j])
            if pending is None:
                if tpc and c / O[e, j] - 1 >= tpc:
                    pending = "止盈"
                elif use_death and DEATH[d, j]:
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


# ================================================================ 现行规则回测（网页"回测"页的数据）
RUNS, RUNS_TEST = 200, 100
OFF = {"oversold": "近期超卖或底背离", "macd_turn": "MACD柱拐头", "breakout": "突破箱体上沿"}      # config 的 skip -> abc_optimize.components 的名字
ORDER = {"vol": "波动最小", "turnover": "换手最低", "small_cap": "流通市值最小"}
G = {}


def pc(x, nd=1):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def rule_text(key: str, v) -> str:
    return {"market_ma": f"大盘强势（沪深300 在 {v} 周线上）", "sector_top": f"板块强势（行业涨幅前 {1 - v:.0%}）" if key == "sector_top" else "",
            "turnover_max": f"换手低（最低的 {v:.0%}）" if key == "turnover_max" else "", "pb_max": f"市净率低（最低的 {v:.0%}）" if key == "pb_max" else "",
            "order": f"优先{ORDER.get(v, v)}"}[key]


def form_of(k, drop=()):
    m = G["filt"].copy()
    for name, x in G["comp"][k].items():
        if name not in drop:
            m &= x
    return m


def job(a):
    """a = (标准, 不用的形态条件, 规则, 次数, 是否按顺序取)。"""
    import small_account as sa
    from anchor_vs_js import stats
    from screener import abc_rules
    k, drop, rule, runs, ordered = a
    form = G["buyO"] if k == "O" else form_of(k, drop)
    B = abc_rules.buys(form, rule, G["X"])
    s0, d = G["start_i"], G["dates"][G["start_i"]:]
    B[:s0] = False
    sa.TP, sa.HOLD = G["tp"], G["hold"]
    sa.G.update({x: G[x] for x in ("O", "C", "H", "lim", "bc", "start_i")}, S=B, is_last=None, rank_n=None,
                prio=abc_rules.select(form, rule, G["X"])[1] if ordered else None)
    rs = [sa.run_one(("S", G["slots"], i)) for i in range(1 if ordered else runs)]
    cv = [pd.Series(r[0], index=d) for r in rs]
    q = pd.DataFrame([stats(x) for x in cv])
    yrs = (d[-1] - d[0]).days / 365.25
    z = q.median()
    mid = int((q["cagr"] - z["cagr"]).abs().values.argmin())
    out = {"cagr": z["cagr"], "train": z["train"], "valid": z["valid"], "mdd": z["mdd"], "sharpe": z["sharpe"], "total": float(cv[mid].iloc[-1] / cv[mid].iloc[0] - 1),
           "lo": q["cagr"].quantile(.25), "hi": q["cagr"].quantile(.75), "n_year": B.sum() / yrs, "buys_year": np.mean([r[1] for r in rs]) / yrs, "expo": np.mean([r[2] for r in rs])}
    return out, pd.DataFrame([sa.yearly(x.values, d) for x in cv]).median(), cv[mid]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start")
    ap.add_argument("--end")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "scripts"))
    import abc_optimize as ao
    from anchor_vs_js import stats
    from legacy_abc import OLD
    from screener import abc_rules
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    t0 = time.time()
    ctx = prepare(cfg, pd.Timestamp(args.start or cfg["backtest"]["start"]), pd.Timestamp(args.end) if args.end else None)
    w, dates, codes, names = ctx["w"], ctx["dates"], list(ctx["codes"]), ctx["names"]
    s0 = int(dates.searchsorted(pd.Timestamp(args.start or cfg["backtest"]["start"])))
    res = strategy.compute(w, names=names, factor=ctx["factor"], idx_close=ctx["idx_close"], cfg=cfg, ind_rank=ctx["ind_rank"], rs_rank=ctx["rsr"], fund=ctx["fund"])
    F = abc_rules.factors(w, w["close"] / ctx["factor"].reindex(codes).values, ctx["fund"])
    lim = np.array([sources.limit_pct(c, names.get(c, "")) for c in codes])
    book = cfg["paper"]["books"]["A"]
    G.update(dates=dates, start_i=s0, O=w["open"].values, C=w["close"].ffill().values, H=w["high"].values, lim=lim, bc=cfg["backtest"],
             slots=book["slots"], tp=book["take_profit"], hold=book["max_days"], X=abc_rules.inputs(res, F, ctx["idx_close"]),
             filt=res["filt"].fillna(False).values.astype(bool), buyO=res["buy"].fillna(False).values.astype(bool), comp={})
    now, K3 = {}, abc_rules.KEYS
    for k in K3:
        G["comp"][k] = ao.components(k, w, res, cfg, codes)[0]
        sx = cfg["strategies"][k]
        ex = sx["exit"]
        assert (ex["take_profit"], ex["max_hold"], cfg["paper"]["books"][k]["slots"]) == (G["tp"], G["hold"], G["slots"]), "三个标准的卖法和纸上账户要一致"
        now[k] = (tuple(OFF[x] for x in sx.get("skip") or []), abc_rules.rule_of(cfg, k))
        assert all(isinstance(x, str) for x in sx), f"{k} 的配置键名被 YAML 误读：{list(sx)}"
        assert (form_of(k, now[k][0]) == res[f"buy_{k}"].fillna(False).values).all(), f"{k} 的形态和实盘代码不一致"
    print(f"准备 {time.time() - t0:.0f}s", flush=True)

    # ---- 要跑的方案
    J, tag = [("O", (), {}, RUNS, False)], [("O", "main", "")]
    for k in K3:
        drop, rule = now[k]
        add = lambda kind, name, d, r, runs=RUNS_TEST, o=False: (J.append((k, d, r, runs, o)), tag.append((k, kind, name)))  # noqa: E731
        add("main", "", drop, rule, RUNS)
        for c in G["comp"][k]:
            if c not in drop:
                add("drop", c, drop + (c,), rule)
        for x in ("market_ma", "sector_top", "turnover_max", "pb_max", "order"):
            if rule.get(x):
                add("drop", rule_text(x, rule[x]), drop, {a: b for a, b in rule.items() if a != x and not (x == "order" and a == "top")})
        add("live", "按优先顺序直接买最前面的（网页名单、纸上账户的做法）", drop, rule, 1, True)
        d, r = (), {}
        add("step", f"旧规则（{OLD[k]['name']}）", d, r)
        for x in ("market_ma", "sector_top"):
            if rule.get(x):
                r = {**r, x: rule[x]}
                add("step", "加：" + rule_text(x, rule[x]), d, r)
        for c in drop:
            d += (c,)
            add("step", f"去掉：{c}", d, r)
        for x in ("turnover_max", "pb_max"):
            if rule.get(x):
                r = {**r, x: rule[x]}
                add("step", "加：" + rule_text(x, rule[x]), d, r)
        add("step", f"加：{rule_text('order', rule['order'])}的 {rule['top']} 只（= 现行规则）", d, rule)
    with mp_.get_context("fork").Pool(4) as p:
        out = p.map(job, J, chunksize=1)
    print(f"{len(J)} 个方案，{time.time() - t0:.0f}s", flush=True)

    # ---- 逐笔：每个买入信号都按同样的卖法算一遍
    arrays = (w["open"].values, w["high"].values, w["low"].values, w["close"].values, res["atr"].values, res["death"].values, res["wrsi"].values, res["rsi"].values)
    ex = {"take_profit": G["tp"], "max_hold": G["hold"] - 1, "death_cross": False}       # 引擎的 held 从买入次日起数

    def grp(tr, by):
        o = []
        for k2, g in tr.groupby(by):
            st = trade_stats(g)
            o.append({"k": str(k2), "n": st["交易数"], "win": r4(st["胜率"]), "avg": r4(st["平均收益"])})
        return o
    dd = dates[s0:]
    bench = ctx["idx_close"].reindex(dd).ffill()
    bench = bench / bench.iloc[0]
    yb = yearly(bench)
    rd = lambda o: {a: r4(b) for a, b in o.items()}  # noqa: E731
    js = {"period": [str(dd[0].date()), str(dd[-1].date())], "slots": G["slots"], "runs": RUNS, "take_profit": G["tp"], "max_days": G["hold"],
          "train": TRAIN, "valid": [VALID[0], str(dd[-1].date())], "bench": {"summary": rd(stats(bench) | {"total": bench.iloc[-1] - 1}), "yearly": yb},
          "equity_dates": [d.strftime("%Y-%m-%d") for d in dd], "bench_equity": [r4(x) for x in bench.values], "strategies": []}
    eq = pd.DataFrame(index=dd)
    for k in ("O",) + K3:
        rows = [(t, o) for t, o in zip(tag, out) if t[0] == k]
        main_, y, cv = next(o for t, o in rows if t[1] == "main")
        form, rule = (G["buyO"], {}) if k == "O" else (form_of(k, now[k][0]), now[k][1])
        B, rk = abc_rules.buys(form, rule, G["X"]), abc_rules.select(form, rule, G["X"])[1]
        ti, ji = np.nonzero(B[s0:])
        sig = [(t + s0, j, int(rk[t + s0, j]) if rk is not None else 0) for t, j in zip(ti, ji)]
        tr = pd.DataFrame(simulate_trades(sig, codes, arrays, lim, ex, cfg["backtest"], dates))
        eq[k] = cv
        pack = lambda kind: [{"name": t[2], **rd(o[0])} for t, o in rows if t[1] == kind]  # noqa: E731
        js["strategies"].append({
            "key": k, "name": strategy_name(cfg, k), "summary": rd(main_), "yearly": {int(a): r4(b) for a, b in y.items()}, "equity": [r4(x) for x in cv.values],
            "trade_stats": rd(trade_stats(tr)), "by_year": grp(tr, pd.to_datetime(tr["signal"]).dt.year), "by_reason": grp(tr, "reason"),
            "by_rank": grp(tr, pd.cut(tr["score"], [0, 3, 6, 99], labels=["第 1~3 名", "第 4~6 名", "第 7~10 名"]).astype(str)) if rk is not None else [],
            "drop": pack("drop"), "live": pack("live"), "steps": pack("step")})
    out_ = ROOT / "reports" / "backtest.json"
    out_.write_text(json.dumps(js, ensure_ascii=False, default=float), encoding="utf-8")
    eq["沪深300"] = bench
    eq.round(4).to_csv(out_.with_suffix(".equity.csv"), encoding="utf-8-sig")

    # ---- 报告
    line = lambda n, x: f"| {n} | {pc(x['cagr'])} | {pc(x['train'])} | {pc(x['valid'])} | {pc(x['mdd'], 0)} | {x['n_year']:.0f} |"  # noqa: E731
    head = ["| 方案 | 年化 | 2017–2022 | 2023 至今 | 最大回撤 | 每年信号 |", "| --- | --- | --- | --- | --- | --- |"]
    L = [f"# 回测报告 {js['period'][0]} ~ {js['period'][1]}", "", f"现行规则（`config.yaml`）。所有标准同样的卖法：{G['slots']} 只等权，收盘涨 {G['tp']:.0%} 或满 {G['hold']} 个交易日卖，不设止损，已扣成本；"
         f"信号多时在优先的前几只里随机挑，跑 {RUNS} 次取中位（条件测试 {RUNS_TEST} 次）。股票池不含已退市股，结果偏乐观。", "",
         "A、B、C 的条件是从一千多种搭配里挑出来的（`reports/abc_mix.md`），逐年滚动检验没有显示出稳定的额外收益，实际要打折看。", "", "## 对比", ""] + head
    L += [line(x["name"], x["summary"]) for x in js["strategies"]]
    b = js["bench"]["summary"]
    L += [f"| 沪深300 | {pc(b['cagr'])} | {pc(b['train'])} | {pc(b['valid'])} | {pc(b['mdd'], 0)} | |", "", "## 逐年", "", "| 年份 | " + " | ".join(x["name"] for x in js["strategies"]) + " | 沪深300 |", "| --- |" + " --- |" * 5]
    L += [f"| {y} | " + " | ".join(pc(x["yearly"].get(y)) for x in js["strategies"]) + f" | {pc(yb[y])} |" for y in yb]
    for x in js["strategies"]:
        t = x["trade_stats"]
        L += ["", f"## {x['name']}", "", f"逐笔 {t.get('交易数', 0):.0f} 笔：胜率 {pc(t.get('胜率'))[1:]}，平均每笔 {pc(t.get('平均收益'), 2)}，平均持有 {t.get('平均持有天数') or 0:.0f} 天。"]
        if x["steps"]:
            L += ["", "从旧规则到现行规则，一步步改：", ""] + head + [line(s["name"], s) for s in x["steps"]]
            L += ["", "现行规则去掉某一个条件：", ""] + head + [line("现行规则", x["summary"])] + [line("去掉 " + s["name"], s) for s in x["drop"]] + [line(s["name"], s) for s in x["live"]]
    text = "\n".join(L) + "\n"
    out_.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
