"""按真实账户规则回测带仓位管理的标准（默认 A2：新版趋势回调）。

    python scripts/account_backtest.py --codes sh603215 sz002026 ... --start 2023-12-22
    python scripts/account_backtest.py --start 2023-12-22          # 不给 --codes 就是全市场

同时跑"不回撤加仓"版本，并和"这些股票等权买入持有"、沪深300 对比。
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from screener import account, fundpanel, sources, store, strategy  # noqa: E402
from screener import indicators as ind  # noqa: E402


def stats(eq: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    return {"总收益": eq.iloc[-1] / eq.iloc[0] - 1,
            "年化": (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1 if yrs > 0 else np.nan,
            "最大回撤": (eq / eq.cummax() - 1).min(),
            "夏普": r.mean() / r.std() * np.sqrt(244) if r.std() > 0 else np.nan}


def pct(x, nd=1):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def build_inputs(cfg, sc, start, end=None, codes=None, top_mv=0.0, strategy_key="A2"):
    """读数据、算信号，返回 simulate() 需要的输入以及基准所需的东西。"""
    given = bool(codes)
    df = store.load_daily(start - pd.Timedelta(days=500))
    if end:
        df = df[df["date"] <= pd.Timestamp(end)]
    codes = [sources.norm_code(c) for c in codes] if codes else None
    if codes:
        df = df[df["code"].isin(codes)]
    w = strategy.to_wide(df)
    del df
    dates = w["close"].index
    codes = list(w["close"].columns)
    uni = store.read_meta("universe").set_index("code")["name"]
    fac = store.read_meta("factors").set_index("code")["factor"].reindex(codes)
    idx = store.read_meta("index").set_index("date")["close"].astype(float)
    idx.index = pd.to_datetime(idx.index)
    qfq = {k: w[k] / fac.values for k in ["open", "high", "low", "close"]}
    fund = fundpanel.build(dates, codes, qfq["close"], cfg, live=False)
    res = strategy.compute(w, names=uni, factor=fac, idx_close=idx, cfg=cfg, fund=fund)
    mkt = strategy.market_state(idx.reindex(dates).ffill(), cfg["market"]["weekly_ma"])["ok"].values
    c = qfq["close"]
    A = dict(dates=dates, codes=codes, O=qfq["open"].values, H=qfq["high"].values, L=qfq["low"].values,
             C=c.values, ATR=(res["atr"] / fac.values).values, MA5=c.rolling(5).mean().values,
             MA20=c.rolling(sc["position"]["ma_exit"]).mean().values, WRSI=res["wrsi"].values,
             LOW5=qfq["low"].rolling(sc["position"]["start_lookback"], min_periods=1).min().values,
             BUY=res[f"buy_{strategy_key}"].fillna(False).values, SCORE=res["score"].values, MKT=mkt,
             lim=np.array([sources.limit_pct(x, uni.get(x, "")) for x in codes]), names=uni.to_dict())
    si = int(dates.searchsorted(start))
    pool_note = "（指定名单）" if given else "（全市场）"
    bh_cols = list(range(len(codes)))
    if top_mv:
        mv = fund.get("float_mv")
        rk = mv.rank(axis=1, pct=True, ascending=False)      # 1 = 最大
        in_pool = (rk <= top_mv).fillna(False).values
        A["BUY"] = A["BUY"] & in_pool
        pool_note = f"（每天流通市值前 {top_mv:.0%}，起始日约 {int(in_pool[si].sum())} 只）"
        bh_cols = list(np.nonzero(in_pool[si])[0])

    return A, si, dict(dates=dates, codes=codes, c=c, idx=idx, pool_note=pool_note, bh_cols=bh_cols, close_df=c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="A2")
    ap.add_argument("--codes", nargs="*")
    ap.add_argument("--start", default="2023-12-22")
    ap.add_argument("--end")
    ap.add_argument("--capital", type=float, default=1_000_000)
    ap.add_argument("--seeds", type=int, default=5, help="同一天信号多于空位时随机挑，跑几次")
    ap.add_argument("--top-mv", type=float, default=0,
                    help="只在当天流通市值排名前 X 的股票里买（0.5 = 前 50%）；每天动态计算")
    ap.add_argument("--out", default=str(ROOT / "reports" / "account_A2_test"))
    args = ap.parse_args()
    t0 = time.time()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    sc = cfg["strategies"][args.strategy]
    start = pd.Timestamp(args.start)

    A, si, X = build_inputs(cfg, sc, start, args.end, args.codes, args.top_mv, args.strategy)
    dates, codes, c, idx, pool_note, bh_cols = X["dates"], X["codes"], X["c"], X["idx"], X["pool_note"], X["bh_cols"]
    runs, mc = {}, {}
    for tag, addb in [("完整规则", True), ("不回撤加仓", False)]:
        pcfg = copy.deepcopy(sc["position"])
        pcfg["add_back"] = addb
        allr = []
        for sd in range(args.seeds):
            eq, fills, closed = account.simulate(**A, cfg_pos=pcfg, exit_cfg=sc["exit"], bc=cfg["backtest"],
                                                start_i=si, capital=args.capital, seed=sd)
            allr.append((stats(eq["equity"]), eq, fills, closed))
        allr.sort(key=lambda x: x[0]["总收益"])
        mid = allr[len(allr) // 2]
        runs[tag] = mid[1:]
        mc[tag] = [x[0]["总收益"] for x in allr]

    # 基准：这些股票等权买入持有、沪深300
    cl = c.iloc[si:, bh_cols]
    first = cl.bfill().iloc[0]
    bh = (cl.ffill() / first).mean(axis=1)
    hs = idx.reindex(dates[si:]).ffill()
    hs = hs / hs.iloc[0]

    eq0, fills0, closed0 = runs["完整规则"]
    L = [f"# 账户回测：{sc['name']}（{args.strategy}）", "",
         f"区间 {dates[si].date()} ~ {dates[-1].date()}，初始资金 {args.capital:,.0f} 元，股票池 {len(codes)} 只"
         + pool_note + "。规则见 `screener/account.py` 开头。", ""]
    if args.codes:
        L += ["> **注意**：这批股票是按今天的信号挑出来的（现在正处于强势），用它们回测过去会偏乐观，"
              "这个结果只用来检查规则执行是否合理，不能当作策略好坏的结论。", ""]
    L += ["## 总体", "", f"同一天信号多于可用资金时随机挑选，每个方案跑 {args.seeds} 次，表中是总收益处于中位数的那一次。", "",
          "| 方案 | 总收益 | 年化 | 最大回撤 | 夏普 | 交易笔数 | 胜率 | 总收益范围 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for tag, (eq, fills, closed) in runs.items():
        s = stats(eq["equity"])
        win = (closed["pnl"] > 0).mean() if len(closed) else np.nan
        L.append(f"| {tag} | {pct(s['总收益'])} | {pct(s['年化'])} | {pct(s['最大回撤'])} | {s['夏普']:.2f} | "
                 f"{len(closed)} | {pct(win, 0).lstrip('+')} | {pct(min(mc[tag]))} ~ {pct(max(mc[tag]))} |")
    for tag, ser in [("股票池等权买入持有" if args.top_mv else "这些股票等权买入持有", bh), ("沪深300", hs)]:
        s = stats(ser)
        L.append(f"| {tag} | {pct(s['总收益'])} | {pct(s['年化'])} | {pct(s['最大回撤'])} | {s['夏普']:.2f} | - | - | - |")

    if len(closed0):
        cs = closed0.sort_values("entry")
        st2 = cs[cs["stage2"]]
        expo = 1 - eq0["cash"] / eq0["equity"]
        L += ["", "## 执行情况（完整规则）", "",
              f"- 平均仓位 {expo.mean():.1%}，完全空仓的天数占 {(eq0['n'] == 0).mean():.0%}，最多同时持有 {int(eq0['n'].max())} 只。",
              f"- 期间买入信号 {int(A['BUY'][si:].sum())} 个，有信号的交易日 {int(A['BUY'][si:].any(axis=1).sum())} / {len(dates) - si} 天。",
              f"- 共 {len(cs)} 笔持仓，其中 {len(st2)} 笔进入过阶段 2（收盘涨幅 ≥ 20%）。",
              f"- 加仓/回补 {int((fills0['action'] == '加仓').sum())} 次，部分减仓 "
              f"{int(fills0['reason'].str.contains('减仓|减原持仓').sum())} 次。", "",
              "### 卖出原因（按笔）", "", "| 原因 | 笔数 | 平均收益 | 合计盈亏(元) |", "| --- | --- | --- | --- |"]
        for k, g in cs.groupby("reason"):
            L.append(f"| {k} | {len(g)} | {pct(g['ret'].mean())} | {g['pnl'].sum():,.0f} |")
        L += ["", "### 每只股票", "", "| 代码 | 名称 | 笔数 | 合计盈亏(元) | 最好一笔 | 最差一笔 |", "| --- | --- | --- | --- | --- | --- |"]
        per = list(cs.groupby(["code", "name"]))
        per.sort(key=lambda x: -abs(x[1]["pnl"].sum()))
        if len(per) > 30:
            L.append(f"（共 {len(per)} 只，只列盈亏绝对值最大的 30 只）")
        for (k, nm), g in per[:30]:
            L.append(f"| {k} | {nm} | {len(g)} | {g['pnl'].sum():,.0f} | {pct(g['ret'].max())} | {pct(g['ret'].min())} |")
        L += ["", "### 进入阶段 2 的持仓明细", ""]
        if len(st2):
            L += ["| 代码 | 名称 | 买入 | 结束 | 最高涨幅 | 收益 | 结束原因 | 过程 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
            for r in st2.itertuples():
                L.append(f"| {r.code} | {r.name} | {r.entry:%Y-%m-%d} | {r.exit:%Y-%m-%d} | {pct(r.max_gain)} | "
                         f"{pct(r.ret)} | {r.reason} | {r.events} |")
        else:
            L.append("（没有）")
    L += ["", "## 说明", "", "- 价格用前复权，成交在信号次日开盘；佣金 0.025%×2、印花税 0.05%、滑点 0.1%×2；100 股整数。",
          "- \"收益\"= 这只股票所有买卖的盈亏 ÷ 累计投入。", f"- 用时 {time.time() - t0:.0f} 秒。"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    fills0.to_csv(out.with_suffix(".fills.csv"), index=False, encoding="utf-8-sig")
    closed0.to_csv(out.with_suffix(".positions.csv"), index=False, encoding="utf-8-sig")
    js = {"period": [str(dates[si].date()), str(dates[-1].date())], "codes": codes,
          "runs": {t: {**{k: float(v) for k, v in stats(e["equity"]).items()}, "n": len(cl_)}
                   for t, (e, _, cl_) in runs.items()},
          "equity": {"dates": [d.strftime("%Y-%m-%d") for d in eq0.index],
                     **{t: [round(float(x) / args.capital, 4) for x in e["equity"]] for t, (e, _, _) in runs.items()},
                     "等权持有": [round(float(x), 4) for x in bh.values], "沪深300": [round(float(x), 4) for x in hs.values]}}
    out.with_suffix(".json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
