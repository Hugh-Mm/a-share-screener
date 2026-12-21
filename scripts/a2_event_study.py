"""新版 A（A2）信号事件研究：买入后 12 周的走势，用来设计卖出规则的时间节奏。

每个信号：信号日收盘确认，第二天开盘买入（开盘涨停跳过），跟踪之后 60 个交易日的收盘、最低价、
沪深300、周RSI、20 日线。不设任何卖出规则，只看"如果一直拿着会怎样"，再分析各种卖出条件触发后的后续表现。

    python scripts/a2_event_study.py
结果：reports/a2_event_study.md
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from screener import fundpanel, sources, store, strategy  # noqa: E402

H = 60
TRAIN = ("2017-01-01", "2022-12-31")
VALID = ("2023-01-01", "2099-12-31")


def P(x, nd=2):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def Q(x):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:.0f}%"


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
    qfq = w["close"] / fac.values
    fund = fundpanel.build(dates, codes, qfq, cfg, live=False)
    res = strategy.compute(w, names=uni, factor=fac, idx_close=idx, cfg=cfg, fund=fund)
    print(f"信号计算 {time.time() - t0:.0f}s", flush=True)

    O, C, L = w["open"].values, w["close"].ffill().values, w["low"].values
    Craw = w["close"].values
    ATR, WR = res["atr"].values, res["wrsi"].ffill().values
    DR = res["rsi"].ffill().values
    MA20 = w["close"].ffill().rolling(20, min_periods=20).mean().values
    LOW5 = w["low"].rolling(5, min_periods=1).min().values
    IX = idx.reindex(dates).ffill().values
    lim = np.array([sources.limit_pct(c, uni.get(c, "")) for c in codes])
    n, m = C.shape
    pad = lambda a: np.vstack([a, np.full((H + 2, a.shape[1]), np.nan)])  # noqa: E731
    Cp, Lp, WRp, MAp, DRp = pad(C), pad(L), pad(WR), pad(MA20), pad(DR)
    IXp = np.r_[IX, np.full(H + 2, np.nan)]

    BUY = res["buy_A2"].fillna(False).values
    s0 = int(dates.searchsorted(pd.Timestamp(TRAIN[0])))
    ti, ji = np.nonzero(BUY[s0:n - 2])
    ti = ti + s0
    e = ti + 1
    op = O[e, ji]
    ok = np.isfinite(op) & (op < C[ti, ji] * (1 + lim[ji] - 0.003)) & np.isfinite(ATR[ti, ji])
    ti, ji, e, op = ti[ok], ji[ok], e[ok], op[ok]
    k = np.arange(H)
    rows = e[:, None] + k[None, :]
    ret = Cp[rows, ji[:, None]] / op[:, None] - 1                      # 第 0..59 天收盘相对买入价
    low = Lp[rows, ji[:, None]] / op[:, None] - 1
    mret = IXp[rows] / IXp[e - 1][:, None] - 1                          # 沪深300 同期（从信号日收盘算）
    ex = ret - mret
    atrp = ATR[ti, ji] / op
    wr = WRp[rows, ji[:, None]]
    dr = DRp[rows, ji[:, None]]
    below20 = Cp[rows, ji[:, None]] / MAp[rows, ji[:, None]] - 1
    sig_date = dates[ti]
    start_px = np.minimum(np.maximum(LOW5[ti, ji], C[ti, ji] - 3 * ATR[ti, ji]), C[ti, ji] - ATR[ti, ji]) / op - 1
    full = np.isfinite(ret[:, -1])
    print(f"信号 {len(ti)} 个（满 60 天的 {full.sum()} 个） {time.time() - t0:.0f}s", flush=True)

    periods = {"训练期": (sig_date >= pd.Timestamp(TRAIN[0])) & (sig_date <= pd.Timestamp(TRAIN[1])) & full,
               "验证期": (sig_date >= pd.Timestamp(VALID[0])) & full}
    L_ = ["# 新版 A 信号事件研究：买入后 12 周", "",
          f"新版 A（回踩 10 日线后重新站上 5 日线等条件）2017 年以来全市场信号，信号日收盘确认、第二天开盘买入（开盘涨停跳过），"
          f"不设任何卖出规则，跟踪 60 个交易日。训练期 {TRAIN[0]}~{TRAIN[1]}，验证期 {VALID[0]}~{dates[-1].date()}（只统计已满 60 天的信号）。",
          "超额 = 个股收益 − 同期沪深300 收益。未扣交易成本（来回约 0.35%）。", ""]
    for pn, msk in periods.items():
        L_.append(f"- {pn}：{int(msk.sum())} 个信号，ATR 中位数 {np.nanmedian(atrp[msk]) * 100:.1f}% 股价")
    L_.append("")

    # 1 持有期曲线
    L_ += ["## 1. 持有期曲线（如果一直拿着）", "",
           "| 持有 | 训练：平均收益 | 训练：平均超额 | 训练：胜率 | 训练：中位数 | 验证：平均收益 | 验证：平均超额 | 验证：胜率 | 验证：中位数 |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for wk in range(1, 13):
        d = wk * 5 - 1
        cells = []
        for pn, msk in periods.items():
            r, x = ret[msk, d], ex[msk, d]
            cells += [P(np.nanmean(r)), P(np.nanmean(x)), Q(np.nanmean(r > 0)), P(np.nanmedian(r))]
        L_.append(f"| {wk} 周 | " + " | ".join(cells) + " |")

    # 2 前 4 周最深跌幅 vs 最终结果
    L_ += ["", "## 2. 前 4 周最深跌幅（用最低价）", "",
           "最终 12 周收益 ≥ +10% 的算\"好交易\"。看好交易在前 4 周里最深跌过多少：如果很多好交易都先跌了 5%~8%，止损就不能设得太紧。", "",
           "| 前 4 周最深跌到 | 训练：全部交易占比 | 训练：好交易占比 | 验证：全部交易占比 | 验证：好交易占比 |", "| --- | --- | --- | --- | --- |"]
    mae4 = np.nanmin(low[:, :20], axis=1)
    bins = [(0, -0.03), (-0.03, -0.05), (-0.05, -0.08), (-0.08, -0.10), (-0.10, -0.15), (-0.15, -1)]
    for hi_, lo_ in bins:
        cells = []
        for pn, msk in periods.items():
            inb = (mae4 <= hi_) & (mae4 > lo_) if hi_ < 0 else (mae4 > lo_)
            good = msk & (ret[:, -1] >= 0.10)
            cells += [Q(np.mean(inb[msk])), Q(np.mean(inb[good]))]
        lab = f"0 ~ {lo_ * 100:.0f}%" if hi_ == 0 else f"{hi_ * 100:.0f}% ~ {lo_ * 100:.0f}%" if lo_ > -1 else f"低于 {hi_ * 100:.0f}%"
        L_.append(f"| {lab} | " + " | ".join(cells) + " |")

    # 3 止损：触发 vs 拿满 12 周
    L_ += ["", "## 3. 硬止损（收盘跌破就在第二天开盘卖出，近似按触发当天收盘价计）", "",
           "\"止损帮忙\" = 触发止损的那些交易，按止损卖出的收益 − 拿满 12 周的收益（正数说明止损避免了更大的亏损）。", "",
           "| 止损线 | 训练：触发比例 | 训练：触发后若拿满12周 | 训练：止损帮忙 | 训练：全部交易平均（用止损） | 验证：触发比例 | 验证：触发后若拿满12周 | 验证：止损帮忙 | 验证：全部交易平均（用止损） |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    stops = [("−5%", np.full(len(op), -0.05)), ("−8%", np.full(len(op), -0.08)), ("−10%", np.full(len(op), -0.10)),
             ("−2×ATR", -2 * atrp), ("−2.5×ATR", -2.5 * atrp), ("−3×ATR", -3 * atrp), ("跌破起涨价", start_px)]
    for lab, lvl in stops:
        hit = ret <= lvl[:, None]
        first = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
        cells = []
        for pn, msk in periods.items():
            h = msk & (first >= 0)
            exit_ret = np.where(first >= 0, ret[np.arange(len(op)), np.maximum(first, 0)], ret[:, -1])
            cells += [Q(np.mean(h[msk])), P(np.nanmean(ret[h, -1])), P(np.nanmean(exit_ret[h] - ret[h, -1])),
                      P(np.nanmean(exit_ret[msk]))]
        L_.append(f"| {lab} | " + " | ".join(cells) + " |")
    cells = []
    for pn, msk in periods.items():
        cells.append(P(np.nanmean(ret[msk, -1])))
    L_.append(f"\n不设止损、拿满 12 周的平均收益：训练 {cells[0]}，验证 {cells[1]}。")

    # 4 跌破 20 日线
    L_ += ["", "## 4. 跌破 20 日线之后", "", "持有期间第一次收盘跌破（或低于 20 日线 3% 以上），从那天收盘到第 12 周的后续收益。负数说明这时卖出是对的。", "",
           "| 条件 | 发生在 | 训练：发生比例 | 训练：之后到12周 | 验证：发生比例 | 验证：之后到12周 |", "| --- | --- | --- | --- | --- | --- |"]
    for lab, thr in (("收盘跌破 20 日线", 0.0), ("低于 20 日线 3% 以上", -0.03)):
        for wl, (a, b) in (("第 1~4 周", (0, 20)), ("第 5~12 周", (20, 59))):
            cond = below20 < thr
            cond[:, :a] = False
            cond[:, b:] = False
            first = np.where(cond.any(axis=1), cond.argmax(axis=1), -1)
            cells = []
            for pn, msk in periods.items():
                h = msk & (first >= 0)
                after = (1 + ret[h, -1]) / (1 + ret[h, first[h]]) - 1
                cells += [Q(np.mean(h[msk])), P(np.nanmean(after))]
            L_.append(f"| {lab} | {wl} | " + " | ".join(cells) + " |")

    # 5 第 4 / 8 周检查
    L_ += ["", "## 5. 中途检查：到第 N 周还没涨的交易，后面怎样", "",
           "| 检查点 | 条件 | 训练：占比 | 训练：之后到12周 | 训练：其余交易之后到12周 | 验证：占比 | 验证：之后到12周 | 验证：其余交易之后到12周 |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for wk in (4, 6, 8):
        d = wk * 5 - 1
        for lab, cond in (("涨幅不足 1×ATR", ret[:, d] < atrp), ("亏损", ret[:, d] < 0)):
            cells = []
            for pn, msk in periods.items():
                after = (1 + ret[:, -1]) / (1 + ret[:, d]) - 1
                cells += [Q(np.mean(cond[msk])), P(np.nanmean(after[msk & cond])), P(np.nanmean(after[msk & ~cond]))]
            L_.append(f"| 第 {wk} 周 | {lab} | " + " | ".join(cells) + " |")

    # 6 阶段 2：+20%
    L_ += ["", "## 6. 涨到 +20%（进入阶段 2）", ""]
    r20 = ret >= 0.20
    f20 = np.where(r20.any(axis=1), r20.argmax(axis=1), -1)
    for pn, msk in periods.items():
        h = msk & (f20 >= 0)
        wks = (f20[h] // 5 + 1)
        after = (1 + ret[h, -1]) / (1 + ret[h, f20[h]]) - 1
        dist = pd.Series(wks).value_counts(normalize=True).sort_index()
        L_.append(f"- {pn}：12 周内收盘涨到过 +20% 的占 **{Q(np.mean(h[msk]))}**；首次达到的周数中位数 {np.median(wks):.0f} 周"
                  f"（前 4 周达到的占 {Q(dist[dist.index <= 4].sum())}）；达到后继续拿到第 12 周，平均再 {P(np.nanmean(after))}。")

    # 7 周 RSI 70 / 85
    L_ += ["", "## 7. 周 RSI 超过 70 / 85 之后", "",
           "持有期间周 RSI 第一次超过门槛，从那天收盘到第 12 周的后续收益，以及之后 20 个交易日的收益。负数说明在这时卖出（或减仓）是对的。", "",
           "| 门槛 | 训练：发生比例 | 训练：发生时已涨 | 训练：之后20天 | 训练：之后到12周 | 验证：发生比例 | 验证：发生时已涨 | 验证：之后20天 | 验证：之后到12周 |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for thr in (70, 75, 80, 85):
        cond = wr >= thr
        first = np.where(cond.any(axis=1), cond.argmax(axis=1), -1)
        cells = []
        for pn, msk in periods.items():
            h = msk & (first >= 0)
            f = first[h]
            at = ret[h, f]
            a20 = (1 + Cp[np.minimum(e[h] + f + 20, n + H), ji[h]] / op[h] - 1) / (1 + at) - 1
            a12 = (1 + ret[h, -1]) / (1 + at) - 1
            cells += [Q(np.mean(h[msk])), P(np.nanmean(at)), P(np.nanmean(a20)), P(np.nanmean(a12))]
        L_.append(f"| 周 RSI ≥ {thr} | " + " | ".join(cells) + " |")

    # 7b 日 RSI
    L_ += ["", "## 7b. 日 RSI 超过 70 ~ 85 之后", "",
           "持有期间日 RSI(14) 第一次超过门槛（买入当天不算），从那天收盘到之后 20 天、到第 12 周的后续收益。负数说明这时卖出是对的。", "",
           "| 门槛 | 训练：发生比例 | 训练：发生时已涨 | 训练：之后20天 | 训练：之后到12周 | 验证：发生比例 | 验证：发生时已涨 | 验证：之后20天 | 验证：之后到12周 |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for thr in (70, 75, 80, 85):
        cond = dr >= thr
        cond[:, 0] = False
        first = np.where(cond.any(axis=1), cond.argmax(axis=1), -1)
        cells = []
        for pn, msk in periods.items():
            h = msk & (first >= 0)
            f = first[h]
            at = ret[h, f]
            a20 = (1 + Cp[np.minimum(e[h] + f + 20, n + H), ji[h]] / op[h] - 1) / (1 + at) - 1
            a12 = (1 + ret[h, -1]) / (1 + at) - 1
            cells += [Q(np.mean(h[msk])), P(np.nanmean(at)), P(np.nanmean(a20)), P(np.nanmean(a12))]
        L_.append(f"| 日 RSI ≥ {thr} | " + " | ".join(cells) + " |")

    # 8 完整卖出方案对比（按收盘价判断、当天收盘价成交近似）
    idxs = np.arange(len(op))
    hi_close = np.fmax.accumulate(np.nan_to_num(ret, nan=-9), axis=1)
    atr_m = atrp[:, None]

    def policy(stop=None, tp=None, rsi=None, max_d=H - 1, protect=0, trail=None, ma=None, tstop=None, drsi=None):
        exit_d = np.full(len(op), max_d)
        cond = np.zeros_like(ret, dtype=bool)
        dd = np.arange(H)[None, :]
        if stop is not None:
            cond |= ret <= stop
        if tp is not None:
            cond |= ret >= tp
        if rsi is not None:
            cond |= wr >= rsi
        if drsi is not None:
            cond |= (dr >= drsi) & (dd >= 1)
        if trail is not None:
            cond |= (ret <= hi_close - trail * atr_m) & (dd >= protect)
        if ma is not None:
            cond |= (below20 < ma) & (dd >= protect)
        if tstop is not None:
            cond |= (dd == tstop[0]) & (ret < tstop[1] * atr_m)
        cond[:, max_d + 1:] = False
        first = np.where(cond.any(axis=1), cond.argmax(axis=1), max_d)
        exit_d = np.minimum(first, max_d)
        r = ret[idxs, exit_d] - 0.0035
        return r, exit_d + 1

    pols = [
        ("拿满 12 周", dict()),
        ("拿满 4 周", dict(max_d=19)),
        ("拿满 8 周", dict(max_d=39)),
        ("原新版A卖出（近似）：20日线 + 3×ATR移动 + 10天时间止损 + 周RSI≥70", dict(ma=0.0, trail=3, tstop=(9, 1.0), rsi=70)),
        ("12 周 + 涨到 20% 卖", dict(tp=0.20)),
        ("12 周 + 涨到 20% 卖 + 周RSI≥85 卖", dict(tp=0.20, rsi=85)),
        ("12 周 + 周RSI≥85 卖", dict(rsi=85)),
        ("12 周 + 周RSI≥80 卖", dict(rsi=80)),
        ("12 周 + 涨到 20% 卖 + 跌 15% 止损", dict(tp=0.20, stop=-0.15)),
        ("12 周 + 日RSI≥80 卖", dict(drsi=80)),
        ("12 周 + 日RSI≥85 卖", dict(drsi=85)),
        ("12 周 + 涨到 20% 卖 + 日RSI≥80 卖", dict(tp=0.20, drsi=80)),
        ("12 周 + 涨到 20% 卖 + 日RSI≥80 卖 + 周RSI≥85 卖", dict(tp=0.20, drsi=80, rsi=85)),
        ("8 周 + 涨到 20% 卖 + 日RSI≥80 卖", dict(tp=0.20, drsi=80, max_d=39)),
        ("保护期 4 周后 3×ATR 移动止损 + 20% 卖 + 周RSI≥85", dict(trail=3, protect=20, tp=0.20, rsi=85)),
        ("保护期 4 周后 跌破20日线3% 卖 + 20% 卖 + 周RSI≥85", dict(ma=-0.03, protect=20, tp=0.20, rsi=85)),
    ]
    L_ += ["", "## 8. 完整卖出方案对比（已扣来回成本 0.35%）", "",
           "按收盘价判断、按当天收盘价成交近似。\"按天平均\"先对同一天的信号取平均再对天数平均，避免信号扎堆。", "",
           "| 卖出方案 | 训练：平均 | 训练：按天平均 | 训练：胜率 | 训练：平均持有天数 | 验证：平均 | 验证：按天平均 | 验证：胜率 | 验证：平均持有天数 |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for lab, kw in pols:
        r, hd = policy(**kw)
        cells = []
        for pn, msk in periods.items():
            dm = pd.Series(r[msk]).groupby(np.asarray(sig_date[msk])).mean().mean()
            cells += [P(np.nanmean(r[msk])), P(dm), Q(np.nanmean(r[msk] > 0)), f"{np.mean(hd[msk]):.0f}"]
        L_.append(f"| {lab} | " + " | ".join(cells) + " |")

    L_ += ["", "## 局限", "", "- 股票池不含已退市股；未扣交易成本（第 8 节除外）；止损按收盘价近似（实际次日开盘可能更差）。",
           "- 同一时期信号很多时，各信号的结果不独立；结论看方向和两段是否一致，不要看小数点后的差别。",
           f"- 用时 {time.time() - t0:.0f} 秒。"]
    (ROOT / "reports" / "a2_event_study.md").write_text("\n".join(L_) + "\n", encoding="utf-8")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
