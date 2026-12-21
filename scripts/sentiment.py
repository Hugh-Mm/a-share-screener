"""短线情绪指标（每天）+ 涨停 / 连板 / 龙头买法的事件测试。

一、情绪指标（全市场，排除 ST、上市 5 天内的新股）
  涨停家数、跌停家数、炸板家数（盘中碰到涨停、收盘没封住）、炸板率 = 炸板 /（涨停 + 炸板）
  连板高度（全市场最高连续涨停天数）、2 连板以上家数
  涨停溢价：昨天涨停的股票，今天开盘 / 收盘相对昨收的平均涨幅；连板溢价同理（昨天 ≥2 连板）

二、事件测试（买入对象不含创业板）：信号日收盘确认，第二天开盘买（开盘涨停买不进就放弃）；T+1，最早第三天卖
  首板        今天涨停、昨天没涨停（排除一字板）
  二板        今天第 2 个连续涨停（排除一字板）
  三板以上    今天第 ≥3 个连续涨停（排除一字板）
  龙头首阴    曾经 ≥3 连板，今天第一次没涨停（"不追高"：等龙头第一次分歧再买）
  龙头首阴·收跌 同上，且今天收跌
  "不追高"过滤：第二天开盘高开不超过 +3% 才买
  卖法：第 2 天开盘 / 第 2 天收盘 / 第 3 天收盘 / 第 5 天收盘 / 止损 -5% 止盈 +10%（最多 5 天）
  成本：单边佣金 0.025%、卖出印花税 0.05%、单边滑点 0.1%，一买一卖合计约 0.3%

三、按情绪分组：信号日的涨停溢价、涨停家数变化、连板高度、炸板率、跌停家数

    python scripts/sentiment.py
结果：reports/sentiment.md，每日指标 reports/sentiment_daily.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from screener import sources, store, strategy  # noqa: E402
from screener import indicators as ind  # noqa: E402

TRAIN = ("2016-03-01", "2022-12-31")
VALID = ("2023-01-01", "2099-12-31")
COST = 0.003
SL, TP, MAXD = -0.05, 0.10, 5


def P(x, nd=2):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def Q(x):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:.0f}%"


def main():
    t0 = time.time()
    df = store.load_daily("2016-01-01")
    w = strategy.to_wide(df)
    del df
    codes, dates = list(w["close"].columns), w["close"].index
    uni = store.read_meta("universe").set_index("code")["name"].reindex(codes).fillna("")
    lim1 = np.array([sources.limit_pct(c, uni.get(c, "")) for c in codes])
    lim = np.broadcast_to(lim1, (len(dates), len(codes))).copy()
    cy = np.array([c[2:5] in ("300", "301", "302") for c in codes]) & (lim1 > 0.15)
    lim[np.ix_(dates < pd.Timestamp("2020-08-24"), cy)] = 0.10      # 创业板 2020-08-24 以前是 10%
    st = (uni.str.upper().str.contains("ST") | uni.str.contains("退")).values
    O, H, LO = w["open"].values, w["high"].values, w["low"].values
    Craw = w["close"].values
    PC = ind.prev_valid(w["close"]).values
    V = w["volume"].values
    n, m = Craw.shape
    with np.errstate(all="ignore"):
        r1 = Craw / PC - 1
    # 复权数据异常（单日涨跌超出涨跌停 5 个百分点以上，或价格 ≤ 0）的股票-日子剔除，且影响前后 7 天的交易
    lim_ns = np.broadcast_to(np.array([sources.limit_pct(c, "") for c in codes]), lim.shape).copy()   # 按非 ST 幅度
    lim_ns[np.ix_(dates < pd.Timestamp("2020-08-24"), cy)] = 0.10
    bad = (np.abs(r1) > lim_ns + 0.05) | (Craw <= 0) | (O <= 0)
    bad &= np.cumsum(np.isfinite(Craw), axis=0) > 5
    bad_win = pd.DataFrame(bad).rolling(8, min_periods=1).max().shift(-7).fillna(0).values.astype(bool) | \
        pd.DataFrame(bad).rolling(8, min_periods=1).max().values.astype(bool)
    print("数据异常的股票-日子：", int(bad.sum()), "只股票：", int(bad.any(0).sum()), flush=True)
    elig = (np.cumsum(np.isfinite(Craw), axis=0) > 5) & ~st[None, :] & np.isfinite(Craw) & (V > 0) & ~bad_win
    up_px = PC * (1 + lim - 0.003)
    zt = elig & (Craw >= up_px)
    dt = elig & (Craw <= PC * (1 - lim + 0.003))
    touch = elig & (H >= up_px)
    zb = touch & ~zt
    yizi = zt & (H <= LO * 1.0001)
    lb = np.zeros((n, m), dtype=np.int16)
    for t in range(1, n):
        lb[t] = np.where(zt[t], lb[t - 1] + 1, 0)
    lb[0] = zt[0]
    print(f"涨停识别 {time.time() - t0:.0f}s", flush=True)

    # ---- 每日情绪
    with np.errstate(all="ignore"):
        ro = O / PC - 1
        rc = Craw / PC - 1
    zt_prev = np.zeros_like(zt)
    zt_prev[1:] = zt[:-1] & ~yizi[:-1]           # 昨天涨停（不含一字，一字板一般买不到）
    lb2_prev = np.zeros_like(zt)
    lb2_prev[1:] = (lb[:-1] >= 2) & ~yizi[:-1]
    ok_today = np.isfinite(rc) & (V > 0)

    def avg(mask, x):
        mm = mask & ok_today
        s = np.where(mm, x, 0).sum(1)
        k = mm.sum(1)
        return np.where(k > 0, s / np.maximum(k, 1), np.nan)
    S = pd.DataFrame({
        "涨停": zt.sum(1), "跌停": dt.sum(1), "炸板": zb.sum(1),
        "连板高度": lb.max(1), "2连板以上": (lb >= 2).sum(1),
        "涨停溢价_开": avg(zt_prev, ro), "涨停溢价_收": avg(zt_prev, rc),
        "连板溢价_收": avg(lb2_prev, rc),
        "上涨家数占比": (ok_today & (rc > 0)).sum(1) / np.maximum((ok_today & elig).sum(1), 1),
    }, index=dates)
    S["炸板率"] = S["炸板"] / (S["涨停"] + S["炸板"]).replace(0, np.nan)
    S = S[S.index >= pd.Timestamp(TRAIN[0])]
    S.round(4).to_csv(ROOT / "reports" / "sentiment_daily.csv", encoding="utf-8-sig")
    print(f"情绪指标 {time.time() - t0:.0f}s", flush=True)

    # ---- 事件
    ever3 = np.zeros((n, m), dtype=bool)          # 最近 10 天内出现过 ≥3 连板
    run_max = pd.DataFrame(lb).rolling(10, min_periods=1).max().values
    ever3 = run_max >= 3
    first_neg = np.zeros((n, m), dtype=bool)
    first_neg[1:] = elig[1:] & ~zt[1:] & (lb[:-1] >= 3)          # 昨天还是 ≥3 连板，今天没封住
    # 买入对象排除创业板（300、301 开头）；情绪指标仍按全市场计算
    no_cy = ~np.array([c[2:5] in ("300", "301", "302") for c in codes])[None, :]
    events = {
        "首板": zt & ~yizi & (lb == 1),
        "二板": zt & ~yizi & (lb == 2),
        "三板以上": zt & ~yizi & (lb >= 3),
        "龙头首阴（昨天 ≥3 连板，今天没涨停）": first_neg,
        "龙头首阴·收跌": first_neg & (rc < 0),
        "市场最高板（≥3 板，非一字）": zt & ~yizi & (lb >= 3) & (lb == lb.max(1, keepdims=True)),
    }
    del ever3, run_max
    events = {k: v & no_cy for k, v in events.items()}

    s0 = int(dates.searchsorted(pd.Timestamp(TRAIN[0])))
    period = np.where(dates <= pd.Timestamp(TRAIN[1]), "训练期", "验证期")
    # 情绪分组（按信号日）
    Sf = S.reindex(dates)
    zt20 = Sf["涨停"].rolling(20, min_periods=10).mean()
    groups = {
        "涨停溢价（收）": pd.cut(Sf["涨停溢价_收"], [-1, 0, 0.02, 1], labels=["≤0", "0~2%", ">2%"]),
        "涨停家数 vs 20日均": np.where(Sf["涨停"] >= zt20, "高于均值", "低于均值"),
        "连板高度": pd.cut(Sf["连板高度"], [-1, 3, 5, 99], labels=["≤3", "4~5", "≥6"]),
        "炸板率": pd.cut(Sf["炸板率"], [-1, 0.25, 0.35, 1], labels=["<25%", "25~35%", "≥35%"]),
        "跌停家数": pd.cut(Sf["跌停"], [-1, 5, 20, 99999], labels=["≤5", "6~20", ">20"]),
    }
    groups = {k: np.asarray(v, dtype=object) for k, v in groups.items()}

    def trades(mask, gap_max=None):
        ti, ji = np.nonzero(mask[s0:n - 7])
        ti = ti + s0
        e = ti + 1
        op = O[e, ji]
        c0 = Craw[ti, ji]
        ok = np.isfinite(op) & (op > 0) & (op < c0 * (1 + lim[e, ji] - 0.003)) & ~bad_win[ti, ji]
        if gap_max is not None:
            ok &= op <= c0 * (1 + gap_max)
        ti, ji, e, op = ti[ok], ji[ok], e[ok], op[ok]
        buy = op * (1 + 0.001)
        out = {"t": ti, "gap": op / c0[ok] - 1}

        def sell(px):
            return px * (1 - 0.001) * (1 - 0.00025 - 0.0005) / (buy * (1 + 0.00025)) - 1
        out["第2天开盘"] = sell(O[e + 1, ji])
        out["第2天收盘"] = sell(Craw[e + 1, ji])
        out["第3天收盘"] = sell(Craw[e + 2, ji])
        out["第5天收盘"] = sell(Craw[e + 4, ji])
        # 止损 / 止盈（从第 2 天起，按开盘、最低、最高判断；同一天都碰到按止损算）
        res = np.full(len(e), np.nan)
        done = np.zeros(len(e), dtype=bool)
        for k in range(1, MAXD + 1):
            d = e + k
            o_, h_, l_, c_ = O[d, ji], H[d, ji], LO[d, ji], Craw[d, ji]
            stop, take = op * (1 + SL), op * (1 + TP)
            hit_s = ~done & np.isfinite(l_) & (l_ <= stop)
            px = np.where(o_ <= stop, o_, stop)
            res[hit_s] = sell(px)[hit_s]
            done |= hit_s
            hit_t = ~done & np.isfinite(h_) & (h_ >= take)
            px = np.where(o_ >= take, o_, take)
            res[hit_t] = sell(px)[hit_t]
            done |= hit_t
            if k == MAXD:
                last = ~done & np.isfinite(c_)
                res[last] = sell(c_)[last]
                done |= last
        out["止损-5%/止盈+10%"] = res
        return out

    EXITS = ["第2天开盘", "第2天收盘", "第3天收盘", "第5天收盘", "止损-5%/止盈+10%"]

    def summ(x, idx):
        x = x[idx]
        x = x[np.isfinite(x)]
        if len(x) < 30:
            return None
        win, loss = x[x > 0], x[x <= 0]
        return {"n": len(x), "mean": x.mean(), "win": len(win) / len(x),
                "aw": win.mean() if len(win) else np.nan, "al": loss.mean() if len(loss) else np.nan,
                "pr": (win.mean() / -loss.mean()) if len(win) and len(loss) and loss.mean() < 0 else np.nan}

    def day_avg(x, t, idx):
        s = pd.Series(x[idx], index=t[idx]).dropna()
        return s.groupby(level=0).mean().mean() if len(s) else np.nan

    L = ["# 短线情绪指标与涨停 / 龙头买法测试", "",
         f"区间 {dates[s0].date()} ~ {dates[-1].date()}。训练期 2016-03 ~ 2022，验证期 2023 至今。",
         "信号日收盘确认，**第二天开盘买**（开盘涨停买不进就放弃），T+1 最早第三天卖。成本一买一卖约 0.3% 已扣。",
         "股票池：排除 ST（按现在的名称）和上市 5 天内的新股；不含已退市股。**买入对象不含创业板**（情绪指标仍按全市场算）。", "",
         "## 一、情绪指标概况", "",
         "| 指标 | 训练期中位 | 验证期中位 | 最近 20 天均值 | 最近一天 |", "| --- | --- | --- | --- | --- |"]
    tr = S[S.index <= pd.Timestamp(TRAIN[1])]
    va = S[S.index >= pd.Timestamp(VALID[0])]
    for col in ["涨停", "跌停", "炸板率", "连板高度", "2连板以上", "涨停溢价_开", "涨停溢价_收", "连板溢价_收", "上涨家数占比"]:
        pctcol = col in ("炸板率", "涨停溢价_开", "涨停溢价_收", "连板溢价_收", "上涨家数占比")
        f = (lambda x: P(x) if col.startswith(("涨停溢价", "连板溢价")) else Q(x)) if pctcol else (lambda x: f"{x:.0f}")
        L.append(f"| {col} | {f(tr[col].median())} | {f(va[col].median())} | {f(S[col].tail(20).mean())} | {f(S[col].iloc[-1])} |")

    # 涨停溢价能否预测明天：今天溢价高 → 明天首板买入好不好
    L += ["", "## 二、各买法总体（按笔平均；\"按天\"= 先按信号日平均再平均，避免扎堆）", ""]
    allres = {}
    for ek, mask in events.items():
        for gk, gm in (("", None), ("·不追高（开盘 ≤ +3%）", 0.03)):
            tr_ = trades(mask, gm)
            allres[ek + gk] = tr_
    L += ["| 买法 | 卖法 | 训练：笔数 / 平均 / 按天 / 胜率 / 盈亏比 | 验证：笔数 / 平均 / 按天 / 胜率 / 盈亏比 |", "| --- | --- | --- | --- | --- |"]
    for name, tr_ in allres.items():
        pe = period[tr_["t"]]
        for ex in EXITS:
            cells = []
            for per in ("训练期", "验证期"):
                idx = pe == per
                s = summ(tr_[ex], idx)
                cells.append("-" if s is None else
                             f"{s['n']} / **{P(s['mean'])}** / {P(day_avg(tr_[ex], tr_['t'], idx))} / {Q(s['win'])} / {s['pr']:.2f}")
            L.append(f"| {name} | {ex} | {cells[0]} | {cells[1]} |")
    print(f"事件 {time.time() - t0:.0f}s", flush=True)

    # ---- 打板：盘中碰到涨停价就按涨停价买（含买入后炸板的），T+1 第二天卖
    lb_prev = np.zeros_like(lb)
    lb_prev[1:] = lb[:-1]
    touch_ok = touch & ~yizi & ~bad_win & no_cy
    boards = {"打板·首板（昨天没涨停）": touch_ok & (lb_prev == 0), "打板·二板（昨天首板）": touch_ok & (lb_prev == 1),
              "打板·三板以上": touch_ok & (lb_prev >= 2)}
    L += ["", "## 二·补、打板：盘中碰到涨停价就按涨停价买入（买入后炸板的也算），第二天卖", "",
          "这是\"能排上队\"的理想情况：实际上封得越牢的板越难买到，买到的往往是后来炸板的，真实结果会比这里差。", "",
          "| 买法 | 卖法 | 训练：笔数 / 平均 / 按天 / 胜率 / 盈亏比 | 验证：笔数 / 平均 / 按天 / 胜率 / 盈亏比 | 其中炸板占比 |",
          "| --- | --- | --- | --- | --- | --- |"]
    for bk, mask in boards.items():
        ti, ji = np.nonzero(mask[s0:n - 3])
        ti = ti + s0
        buy = up_px[ti, ji] / (1 - 0.003) * (1 + lim[ti, ji]) / (1 + lim[ti, ji]) * (1 + 0.001)
        buy = PC[ti, ji] * (1 + lim[ti, ji]) * (1 + 0.001)
        pe = period[ti]
        zbr = (~zt[ti, ji]).mean()
        for ex, px in (("第2天开盘", O[ti + 1, ji]), ("第2天收盘", Craw[ti + 1, ji]), ("第3天收盘", Craw[ti + 2, ji])):
            rr = px * (1 - 0.001) * (1 - 0.00025 - 0.0005) / (buy * (1 + 0.00025)) - 1
            cells = []
            for per in ("训练期", "验证期"):
                idx = pe == per
                s_ = summ(rr, idx)
                cells.append("-" if s_ is None else
                             f"{s_['n']} / **{P(s_['mean'])}** / {P(day_avg(rr, ti, idx))} / {Q(s_['win'])} / {s_['pr']:.2f}")
            L.append(f"| {bk} | {ex} | {cells[0]} | {cells[1]} | {Q(zbr)} |")

    # 按情绪分组：用"止损-5%/止盈+10%"和"第2天收盘"两种卖法
    L += ["", "## 三、按信号日情绪分组（平均每笔，已扣成本）", "",
          "看哪种情绪下这些买法能赚钱。样本少于 30 笔不显示。", ""]
    for ex in ["第2天收盘", "止损-5%/止盈+10%"]:
        L += [f"### 卖法：{ex}", ""]
        for ek in ["首板", "二板", "三板以上", "龙头首阴（昨天 ≥3 连板，今天没涨停）", "首板·不追高（开盘 ≤ +3%）",
                   "龙头首阴（昨天 ≥3 连板，今天没涨停）·不追高（开盘 ≤ +3%）"]:
            tr_ = allres[ek]
            pe = period[tr_["t"]]
            L += [f"**{ek}**", "", "| 情绪分组 | 档位 | 训练：笔数 / 平均 / 胜率 / 盈亏比 | 验证：笔数 / 平均 / 胜率 / 盈亏比 |",
                  "| --- | --- | --- | --- |"]
            for gk, g in groups.items():
                gv = g[tr_["t"]]
                for lv in [x for x in pd.unique(g[s0:]) if isinstance(x, str)]:
                    cells = []
                    for per in ("训练期", "验证期"):
                        s = summ(tr_[ex], (pe == per) & (gv == lv))
                        cells.append("-" if s is None else f"{s['n']} / **{P(s['mean'])}** / {Q(s['win'])} / {s['pr']:.2f}")
                    L.append(f"| {gk} | {lv} | {cells[0]} | {cells[1]} |")
            L.append("")
    L += ["## 局限", "",
          "- 只有日线：不知道几点涨停、封单多大、能否排上队；打板和盘中低吸都没法测，这里只测\"第二天开盘买\"。",
          "- 止损止盈按日内最高最低价判断，同一天都碰到时按止损算（偏保守）；跌停卖不出没有处理（偏乐观）。",
          "- ST 按现在的名称判断（过去戴帽摘帽的没区分）；不含已退市股。创业板 2020-08-24 以前按 10% 涨跌停。",
          "- 日线已改为标准乘法复权（scripts/fix_adjust.py）；仍有单日涨跌超出涨跌停（按非 ST 幅度）5 个百分点以上的，前后 7 天不计入（多为重整复牌）。",
          f"- 用时 {time.time() - t0:.0f} 秒。"]
    out = ROOT / "reports" / "sentiment.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
