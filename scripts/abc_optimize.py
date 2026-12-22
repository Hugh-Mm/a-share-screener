"""标准 A / B / C 的参数优化：持有 1~4 周、放宽止损、去掉亏钱的条件。

第一步：卖法（买点不变）
  持有上限 5 / 10 / 15 / 20 个交易日 × 止损 3 / 5 倍 ATR 移动止损或不设止损
  再在最好的卖法上分别试：加回 MACD 死叉卖、周 RSI ≥ 70 卖、+6 倍 ATR 止盈、10 天不涨 1 倍 ATR 就卖
第二步：买点（用第一步选出的卖法）
  逐条去掉一个买入条件；去掉后训练期更好的，视为"亏钱的条件"不再使用
  另外试加因子池过滤（低波动 + 低换手 + 低 PB 综合排名前 10% / 30% / 50%）
第三步：把第二步里训练期有帮助的改动合在一起，看最终版本

评价（都已扣成本、含分红，不看大盘）：
  每笔：按天平均收益（先按信号日平均再平均）、胜率、盈亏比、平均持有天数
  账户：最多 5 只，同一天信号多于空位时随机挑，跑 20 次取中位的年化、最大回撤
选择只看训练期（2017–2022），验证期（2023 至今）用来确认。

    python scripts/abc_optimize.py --which A
结果：reports/optimize_A.md
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import backtest as bt  # noqa: E402
from screener import fundpanel, sources, store, strategy  # noqa: E402
from screener import indicators as ind  # noqa: E402

START = pd.Timestamp("2017-01-01")
TRAIN, VALID = bt.TRAIN, bt.VALID
SLOTS, SEEDS = 5, 20
NOSTOP = 99.0


def P(x, nd=2):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def Q(x):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:.0f}%"


def components(which, w, res, cfg, codes):
    """各标准买点拆成独立条件（bool 宽表 ndarray），以及基础过滤。"""
    c, h, l, v = w["close"], w["high"], w["low"], w["volume"]
    dc = cfg["daily"]
    lb = dc["lookback"]
    S = cfg["strategies"][which]
    pc_ = ind.prev_valid(c)
    r = res["rsi"]
    rmin = r.rolling(lb, min_periods=1).min()
    ma5 = c.rolling(5, min_periods=5).mean()
    ma60 = c.rolling(60, min_periods=60).mean()
    vol_ma = res["vol_ma"]
    comp = {}
    if which == "A":
        maA = c.rolling(S["touch_ma"], min_periods=S["touch_ma"]).mean()
        comp = {
            "周线向上": res["trend"],
            f"碰{S['touch_ma']}日线": (l / maA).rolling(lb, min_periods=1).min() <= 1 + S["touch_tol"],
            f"RSI {S['rsi_low']}~{S['rsi_high']}": (rmin >= S["rsi_low"]) & (rmin <= S["rsi_high"]),
            "缩量": (v.rolling(5, min_periods=3).mean() / v.rolling(20, min_periods=10).mean()).shift(1) < S["shrink_ratio"],
            "60日线上方": pc_ > ind.prev_valid(ma60) * 0.98,
            "收盘高于昨日最高": c > ind.prev_valid(h),
            "站上5日线": c > ma5,
            f"量比>{S['vol_ratio']}": v / vol_ma > S["vol_ratio"],
        }
    elif which == "B":
        mal = c.rolling(S["ma_long"], min_periods=int(S["ma_long"] * 0.8)).mean()
        hist = res["dif"] - res["dea"]
        h1 = ind.prev_valid(hist)
        h2 = h1.shift(1)
        comp = {
            f"{S['ma_long']}日线不向下": mal >= mal.shift(20),
            "近期超卖或底背离": (rmin < S["oversold"]) | res["div"],
            "MACD柱拐头": (hist > h1) & (h1 <= h2),
            "MACD柱在零轴下": hist < 0,
            "收阳": c > w["open"],
            "收涨": c > pc_,
        }
    elif which == "C":
        n = S["box_days"]
        box_hi = h.rolling(n, min_periods=n).max().shift(1)
        box_lo = l.rolling(n, min_periods=n).min().shift(1)
        comp = {
            "周线向上": res["trend"],
            f"{n}日窄幅整理": (box_hi - box_lo) / pc_ <= S["box_max_range"],
            "突破箱体上沿": c > box_hi,
            f"量比>{S['vol_ratio']}": v / vol_ma > S["vol_ratio"],
            f"RSI {S['rsi_min']}~{S['rsi_max']}": (r >= S["rsi_min"]) & (r <= S["rsi_max"]),
        }
    comp = {k: x.fillna(False).values.astype(bool) for k, x in comp.items()}
    return comp, res["filt"].fillna(False).values.astype(bool)


def factor_rank(w, ctx, res, cfg, codes, dates):
    """低波动 + 低换手 + 低 PB 综合排名百分位（1 = 最好），只在基础股票池内排。"""
    c, v = w["close"], w["volume"]
    fac = ctx["factor"].reindex(codes)
    qfq = c / fac.values
    fund = ctx["fund"]
    fmv = fund["float_mv"]
    names = ctx["names"].reindex(codes).fillna("")
    not_st = ~(names.str.upper().str.contains("ST") | names.str.contains("退")).values
    univ = (c.notna().cumsum() >= 60) & c.notna() & not_st & (res["amt20"] >= 3e7) & (fmv >= 1e9)
    univ &= ~fund["unlock_bad"].fillna(False) & ~(fund["loss_streak"] >= 4).fillna(False)
    rr = c / ind.prev_valid(c) - 1
    vol20 = rr.rolling(20, min_periods=15).std()
    turn20 = (v * 100 * qfq / fmv).rolling(20, min_periods=10).mean()
    fin = fundpanel._read("fin_q").dropna(subset=["equity"]).copy()
    fin["avail"] = fin["period"].map(fundpanel.avail_date)
    equity = fundpanel._asof_wide(fin, "equity", dates, codes)
    bp = equity / (qfq * store.read_meta("shares").set_index("code")["total_shares"].reindex(codes).values)
    pct = None
    for x, d in [(vol20, -1), (turn20, -1), (bp, +1)]:
        p = x.where(univ).rank(axis=1, pct=True)
        p = 1 - p if d < 0 else p
        pct = p if pct is None else pct + p
    return (pct / 3).where(univ).rank(axis=1, ascending=False, pct=True).values


class Runner:
    def __init__(self, which, ctx, cfg, res, w):
        self.which, self.ctx, self.cfg = which, ctx, cfg
        dates = ctx["dates"]
        self.dates = dates
        self.s0 = int(dates.searchsorted(START))
        self.codes = ctx["codes"]
        self.arrays = (w["open"].values, w["high"].values, w["low"].values, w["close"].values,
                       res["atr"].values, res["death"].values, res["wrsi"].values, res["rsi"].values)
        self.lim = np.array([sources.limit_pct(c, ctx["names"].get(c, "")) for c in self.codes])
        self.closes = {j: w["close"].values[:, j] for j in range(len(self.codes))}
        self.cache = {}

    def run(self, mask, ex, tag):
        key = (tag, tuple(sorted(ex.items())))
        if key in self.cache:
            return self.cache[key]
        ti, ji = np.nonzero(mask[self.s0:])
        ti = ti + self.s0
        sig = list(zip(ti, ji, np.zeros(len(ti), dtype=int)))
        trs = bt.simulate_trades(sig, self.codes, self.arrays, self.lim, ex, self.cfg["backtest"], self.dates)
        t = pd.DataFrame(trs, columns=["code", "signal", "entry_i", "exit_i", "entry_date", "exit_date", "entry",
                                       "exit", "ret", "hold", "reason", "score", "j"])
        out = {"n_year": len(t) / ((self.dates[-1] - self.dates[self.s0]).days / 365.25)}
        for per, (lo, hi) in (("tr", TRAIN), ("va", VALID)):
            x = t[(t["signal"] >= pd.Timestamp(lo)) & (t["signal"] <= pd.Timestamp(hi))]
            if x.empty:
                continue
            win, loss = x[x.ret > 0], x[x.ret <= 0]
            out[f"{per}_day"] = float(x.groupby("signal")["ret"].mean().mean())
            out[f"{per}_avg"] = float(x.ret.mean())
            out[f"{per}_win"] = len(win) / len(x)
            out[f"{per}_pr"] = float(win.ret.mean() / -loss.ret.mean()) if len(win) and len(loss) else np.nan
            out[f"{per}_hold"] = float(x.hold.mean())
        cagr = {"tr": [], "va": [], "all": []}
        mdd = []
        if not t.empty:
            for sd in range(SEEDS):
                cv, _ = bt.portfolio(t, self.closes, self.dates, SLOTS, self.s0, "random", sd)
                e = cv["equity"]
                for per, (lo, hi) in (("tr", TRAIN), ("va", VALID)):
                    s = e[(e.index >= pd.Timestamp(lo)) & (e.index <= pd.Timestamp(hi))]
                    yrs = (s.index[-1] - s.index[0]).days / 365.25
                    cagr[per].append((s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1)
                yrs = (e.index[-1] - e.index[0]).days / 365.25
                cagr["all"].append(e.iloc[-1] ** (1 / yrs) - 1)
                mdd.append((e / e.cummax() - 1).min())
        for k, v in cagr.items():
            out[f"cagr_{k}"] = float(np.median(v)) if v else np.nan
        out["mdd"] = float(np.median(mdd)) if mdd else np.nan
        out["reasons"] = t.groupby("reason")["ret"].agg(["count", "mean"]) if not t.empty else None
        self.cache[key] = out
        return out


def row(name, z):
    return (f"| {name} | {z['n_year']:.0f} | {P(z.get('tr_day'))} / {P(z.get('va_day'))} | "
            f"{Q(z.get('tr_win'))} / {Q(z.get('va_win'))} | {z.get('tr_pr', np.nan):.2f} / {z.get('va_pr', np.nan):.2f} | "
            f"{z.get('tr_hold', np.nan):.1f} | **{P(z['cagr_tr'], 1)}** / {P(z['cagr_va'], 1)} | {P(z['cagr_all'], 1)} | {P(z['mdd'], 1)} |")


HEAD = ["| 方案 | 每年信号 | 每笔按天平均（训练 / 验证） | 胜率 | 盈亏比 | 平均持有天 | 5 只账户年化（训练 / 验证） | 全程年化 | 最大回撤 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]


def score(z):
    """训练期打分：账户年化为主，按天平均为辅（两者都要好）。"""
    return z["cagr_tr"] + 0.5 * (z.get("tr_day") or -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="A")
    args = ap.parse_args()
    which = args.which
    t0 = time.time()
    from legacy_abc import legacy
    cfg = legacy(yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")))
    ctx = bt.prepare(cfg, START)
    w = ctx["w"]
    res = strategy.compute(w, names=ctx["names"], factor=ctx["factor"], idx_close=ctx["idx_close"], cfg=cfg,
                           ind_rank=ctx["ind_rank"], rs_rank=ctx["rsr"], fund=ctx["fund"])
    comp, base = components(which, w, res, cfg, ctx["codes"])
    full = base.copy()
    for x in comp.values():
        full &= x
    chk = res[f"buy_{which}"].fillna(False).values
    print(f"复现检查：自算 {full.sum()}，程序 {chk.sum()}，一致 {(full == chk).all()}  {time.time() - t0:.0f}s", flush=True)
    frank = factor_rank(w, ctx, res, cfg, ctx["codes"], ctx["dates"])
    R = Runner(which, ctx, cfg, res, w)
    name = f"{which} {cfg['strategies'][which]['name']}"
    old_ex = cfg["strategies"][which]["exit"]

    # ---- 第一步：卖法
    L = [f"# 标准 {name}：持有 1~4 周、放宽止损、去掉亏钱的条件", "",
         f"区间 2017-01 ~ {ctx['dates'][-1].date()}。训练期 2017–2022，验证期 2023 至今。已扣成本、含分红，**不看大盘**。",
         f"账户：最多 {SLOTS} 只等权，信号多于空位时随机挑，跑 {SEEDS} 次取中位。**选择只看训练期**，验证期用来确认。", "",
         "## 一、卖法（买点不变）", ""] + HEAD
    z0 = R.run(full, old_ex, "full")
    L.append(row("现在的卖法（3 倍 ATR 移动止损 + MACD 死叉 + 周RSI≥70 + 10 天时间止损）", z0))
    grid = {}
    for hold in (5, 10, 15, 20):
        for mult in (3.0, 5.0, NOSTOP):
            ex = {"atr_mult": mult, "death_cross": False, "max_hold": hold}
            nm = f"持有 ≤{hold} 天，" + ("不设止损" if mult == NOSTOP else f"{mult:.0f} 倍 ATR 移动止损")
            grid[nm] = (ex, R.run(full, ex, "full"))
            L.append(row(nm, grid[nm][1]))
            print(nm, f"{grid[nm][1]['cagr_tr']:+.1%}", f"{time.time() - t0:.0f}s", flush=True)
    best_nm = max(grid, key=lambda k: score(grid[k][1]))
    best_ex, zb = grid[best_nm]
    L += ["", f"训练期最好：**{best_nm}**。在它上面分别加回 / 加上：", ""] + HEAD + [row(best_nm + "（基础）", zb)]
    adds = {"+ MACD 死叉卖": {"death_cross": True}, "+ 周RSI≥70 卖": {"weekly_rsi_overbought": 70},
            "+ 盘中到 +6 倍 ATR 止盈": {"take_profit_atr": 6.0}, "+ 10 天不涨 1 倍 ATR 就卖": {"time_stop_days": 10, "time_stop_atr": 1.0}}
    kept, added = dict(best_ex), []
    for nm, a in adds.items():
        ex = dict(best_ex, **a)
        z = R.run(full, ex, "full")
        L.append(row(nm, z) + (" ✓" if score(z) > score(zb) else ""))
        if score(z) > score(zb):
            kept.update(a)
            added.append(nm[2:])
    exit_final = kept
    zf = R.run(full, exit_final, "full")
    ex_desc = (f"持有 ≤{exit_final['max_hold']} 天；" + ("不设止损" if exit_final["atr_mult"] == NOSTOP else f"{exit_final['atr_mult']:.0f} 倍 ATR 移动止损")
               + "".join(f"；{a}" for a in added))
    L += ["", f"**选定卖法**：{ex_desc}", "", "选定卖法的卖出原因：", "", "| 原因 | 笔数 | 平均收益 |", "| --- | --- | --- |"]
    if zf["reasons"] is not None:
        for rsn, rr in zf["reasons"].iterrows():
            L.append(f"| {rsn} | {int(rr['count'])} | {P(rr['mean'])} |")
    print("卖法选定", exit_final, f"{time.time() - t0:.0f}s", flush=True)

    # ---- 第二步：买点
    L += ["", "## 二、买点（用选定卖法）：逐条去掉一个条件，或加因子池", "",
          "\"✗ 去掉\" = 去掉这条后训练期更好，说明这条条件在亏钱，不再使用。"] + [""] + HEAD + [row("全部条件", zf)]
    drop = []
    for k in comp:
        m = base.copy()
        for k2, x in comp.items():
            if k2 != k:
                m &= x
        z = R.run(m, exit_final, f"drop:{k}")
        better = score(z) > score(zf)
        L.append(row(f"去掉 {k}", z) + (" ✗ 去掉" if better else ""))
        if better:
            drop.append(k)
    pool_pick, zbest_pool = None, zf
    for p in (0.10, 0.30, 0.50):
        m = full & (frank <= p)
        z = R.run(m, exit_final, f"pool:{p}")
        good = score(z) > score(zbest_pool)
        L.append(row(f"+ 因子池前 {p:.0%}", z) + (" ✓" if good else ""))
        if good:
            pool_pick, zbest_pool = p, z
    print("买点筛选完", drop, pool_pick, f"{time.time() - t0:.0f}s", flush=True)

    # ---- 第三步：合并
    keep_c = [k for k in comp if k not in drop]
    m = base.copy()
    for k in keep_c:
        m &= comp[k]
    if pool_pick:
        m &= frank <= pool_pick
    zz = R.run(m, exit_final, f"final:{','.join(keep_c)}:{pool_pick}")
    L += ["", "## 三、最终版本", "",
          f"- 买点保留：{'、'.join(keep_c) or '（无，只剩基础过滤）'}",
          f"- 不再使用：{'、'.join(drop) or '无'}",
          f"- 因子池：{'前 ' + format(pool_pick, '.0%') if pool_pick else '不加'}",
          f"- 卖法：{ex_desc}", ""] + HEAD + [row("原来的标准（现在的买点和卖法）", z0), row("只改卖法", zf), row("最终版本", zz)]
    if zz["reasons"] is not None:
        L += ["", "最终版本的卖出原因：", "", "| 原因 | 笔数 | 平均收益 |", "| --- | --- | --- |"]
        for rsn, rr in zz["reasons"].iterrows():
            L.append(f"| {rsn} | {int(rr['count'])} | {P(rr['mean'])} |")
    L += ["", "## 局限", "",
          "- 同时比较了几十种组合，训练期挑出来的最好方案有运气成分；要看验证期是否也好。",
          "- 股票池不含已退市股；止损按日内最低价触发（同一天到止损和止盈按止损算）；账户不按 100 股取整。",
          f"- 用时 {time.time() - t0:.0f} 秒。"]
    out = ROOT / "reports" / f"optimize_{which}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
