"""增量检验：新版 A（A2）买点，比"同一天同一个池子里随便买"多赚吗？

做法（同日对照）：
  每个 A2 信号：信号日收盘确认，第二天开盘买入（开盘涨停跳过），看之后 4 / 8 / 12 周的收益。
  对照组：同一天、同一个池子里所有可买的股票，同样第二天开盘买入、持有同样时间的平均收益。
  增量 = 信号股收益 − 对照组平均。大盘涨跌、信号扎堆在同一天的影响都被对照组抵消。

池子：
  全市场池   非ST、上市满60天、20日均成交额≥3000万、流通市值≥10亿、30天内无大额解禁、非连续4季扣非亏损
  因子池     全市场池里，低波动（20日）+ 低换手（20日）+ 低PB 三个百分位等权，每天排前 5% / 10% / 20% / 40%

显著性：按"信号日"算每天的平均增量，再按季度整块重抽样（bootstrap 2000 次），给 95% 区间。
          持有期 12 周会让相邻日子重叠，按季度整块抽样能把这种重叠考虑进去。
市场状态：按信号日沪深300 过去 60 个交易日涨跌分三类：上涨（≥+5%）、下跌（≤−5%）、震荡。

    python scripts/a2_increment.py
结果：reports/a2_increment.md
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from screener import fundpanel, sources, store, strategy  # noqa: E402
from screener import indicators as ind  # noqa: E402

TRAIN = ("2017-01-01", "2022-12-31")
VALID = ("2023-01-01", "2099-12-31")
HZ = {"4周": 20, "8周": 40, "12周": 60}
TP, COST = 0.20, 0.0035          # 20% 止盈；双边成本约 0.35%
POOLS_PCT = {"因子池前5%": 0.05, "因子池前10%": 0.10, "因子池前20%": 0.20, "因子池前40%": 0.40}
B = 2000
warnings.filterwarnings("ignore", message="Mean of empty slice")


def P(x, nd=2):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def Q(x):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:.0f}%"


def boot_ci(day_vals: pd.Series, seed=0):
    """day_vals：index=信号日，值=当天平均增量。按季度整块重抽样，返回 (均值, 下限, 上限, 为正的比例)。"""
    s = day_vals.dropna()
    if len(s) < 10:
        return np.nan, np.nan, np.nan, np.nan
    q = s.index.to_period("Q")
    blocks = [g.values for _, g in s.groupby(q)]
    nb = len(blocks)
    rng = np.random.default_rng(seed)
    means = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, nb, nb)
        v = np.concatenate([blocks[k] for k in pick])
        means[b] = v.mean()
    return s.mean(), np.quantile(means, 0.025), np.quantile(means, 0.975), (means > 0).mean()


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
    shares = store.read_meta("shares").set_index("code")
    c, v = w["close"], w["volume"]
    qfq = c / fac.values
    fund = fundpanel.build(dates, codes, qfq, cfg, live=False)
    res = strategy.compute(w, names=uni, factor=fac, idx_close=idx, cfg=cfg, fund=fund)
    print(f"信号计算 {time.time() - t0:.0f}s", flush=True)

    # ---- 股票池与三因子
    names = uni.reindex(codes).fillna("")
    not_st = ~(names.str.upper().str.contains("ST") | names.str.contains("退")).values
    float_mv = fund["float_mv"]
    elig = c.notna().cumsum() >= 60
    univ = elig & c.notna() & not_st & (res["amt20"] >= 3e7) & (float_mv >= 1e9)
    univ = univ & ~fund["unlock_bad"].fillna(False) & ~(fund["loss_streak"] >= 4).fillna(False)

    r = c / ind.prev_valid(c) - 1
    vol20 = r.rolling(20, min_periods=15).std()
    amount = v * 100 * qfq
    turn20 = (amount / float_mv).rolling(20, min_periods=10).mean()
    fin = fundpanel._read("fin_q").dropna(subset=["equity"]).copy()
    fin["avail"] = fin["period"].map(fundpanel.avail_date)
    equity = fundpanel._asof_wide(fin, "equity", dates, codes)
    total_mv = qfq * shares["total_shares"].reindex(codes).values
    bp = equity / total_mv
    del fin, amount, r
    U = univ.values
    pct = None
    for x, d in [(vol20, -1), (turn20, -1), (bp, +1)]:
        p = x.where(univ).rank(axis=1, pct=True)
        p = 1 - p if d < 0 else p
        pct = p if pct is None else pct + p
    comp = (pct / 3).where(univ)
    crank = comp.rank(axis=1, ascending=False, pct=True).values      # 1 = 最差，越小越好
    del pct, comp, vol20, turn20, bp, equity, total_mv
    pools = {"全市场池": U}
    for k, p in POOLS_PCT.items():
        pools[k] = U & (crank <= p)
    print(f"股票池 {time.time() - t0:.0f}s", flush=True)

    # ---- 所有股票、所有日子的前瞻收益（第二天开盘买入）
    O = w["open"].values
    C = c.ffill().values
    n, m = C.shape
    lim = np.array([sources.limit_pct(x, uni.get(x, "")) for x in codes])
    op = np.full((n, m), np.nan)
    op[:-1] = O[1:]
    can_buy = np.isfinite(op) & (op < C * (1 + lim - 0.003)) & np.isfinite(C)
    op = np.where(can_buy, op, np.nan)
    R = {}
    for k, h in HZ.items():
        fut = np.full((n, m), np.nan)
        fut[:-h] = C[h:]
        R[k] = fut / op - 1
    # 12 周 + 20% 止盈（收盘涨到 +20% 当天收盘卖），扣成本
    tp = R["12周"].copy()
    hit = np.zeros((n, m), dtype=bool)
    for k in range(60):
        fut = np.full((n, m), np.nan)
        fut[:-(k + 1)] = C[k + 1:]
        rk = fut / op - 1
        new = ~hit & (rk >= TP)
        tp[new] = rk[new]
        hit |= new
    tp[~np.isfinite(R["12周"])] = np.nan
    R["12周+20%止盈(扣成本)"] = tp - COST
    del tp, hit, fut, rk
    print(f"前瞻收益 {time.time() - t0:.0f}s", flush=True)

    BUY = res["buy_A2"].fillna(False).values & can_buy
    s0 = int(dates.searchsorted(pd.Timestamp(TRAIN[0])))
    BUY[:s0] = False

    # 市场状态
    ix = idx.reindex(dates).ffill()
    ix60 = (ix / ix.shift(60) - 1).values
    regime = np.where(ix60 >= 0.05, "上涨", np.where(ix60 <= -0.05, "下跌", "震荡"))
    period = np.where(dates <= pd.Timestamp(TRAIN[1]), "训练期", "验证期")

    # ---- 计算
    rows = []            # 每个 (池子, 持有期, 段) 的汇总
    reg_rows = []
    pool_rows = []
    for pk, G in pools.items():
        sig = BUY & G
        for hk, Rh in R.items():
            ok = G & np.isfinite(Rh)
            ctrl = np.where(ok, Rh, np.nan)
            with np.errstate(all="ignore"):
                cmean = np.nanmean(ctrl, axis=1)
            ti, ji = np.nonzero(sig & np.isfinite(Rh))
            sr = Rh[ti, ji]
            ex = sr - cmean[ti]
            d = pd.DataFrame({"date": dates[ti], "ret": sr, "ctrl": cmean[ti], "ex": ex,
                              "per": period[ti], "reg": regime[ti]})
            for per in ["训练期", "验证期"]:
                x = d[d["per"] == per]
                if x.empty:
                    continue
                day = x.groupby("date")["ex"].mean()
                mu, lo, hi, ppos = boot_ci(day)
                rows.append(dict(pool=pk, hz=hk, per=per, n=len(x), days=day.size, ret=x["ret"].mean(),
                                 ctrl=x["ctrl"].mean(), ex=x["ex"].mean(), ex_day=mu, lo=lo, hi=hi, ppos=ppos,
                                 beat=(x["ex"] > 0).mean()))
                if hk == "12周":
                    for rg in ["上涨", "震荡", "下跌"]:
                        y = x[x["reg"] == rg]
                        if len(y) < 30:
                            reg_rows.append(dict(pool=pk, per=per, reg=rg, n=len(y), ex=np.nan, ex_day=np.nan, ret=np.nan))
                            continue
                        reg_rows.append(dict(pool=pk, per=per, reg=rg, n=len(y), ex=y["ex"].mean(),
                                             ex_day=y.groupby("date")["ex"].mean().mean(), ret=y["ret"].mean()))
            # 池子本身相对全市场池（每 5 天采样）
            if pk != "全市场池":
                Uok = U & np.isfinite(Rh)
                with np.errstate(all="ignore"):
                    umean = np.nanmean(np.where(Uok, Rh, np.nan), axis=1)
                samp = np.arange(s0, n, 5)
                dd = pd.DataFrame({"date": dates[samp], "pool": cmean[samp], "univ": umean[samp],
                                   "per": period[samp]}).dropna()
                dd["ex"] = dd["pool"] - dd["univ"]
                for per in ["训练期", "验证期"]:
                    x = dd[dd["per"] == per].set_index("date")
                    mu, lo, hi, ppos = boot_ci(x["ex"])
                    pool_rows.append(dict(pool=pk, hz=hk, per=per, pool_ret=x["pool"].mean(), univ_ret=x["univ"].mean(),
                                          ex=mu, lo=lo, hi=hi, ppos=ppos))
        print(f"{pk} 完成 {time.time() - t0:.0f}s", flush=True)

    T = pd.DataFrame(rows)
    RG = pd.DataFrame(reg_rows)
    PL = pd.DataFrame(pool_rows)

    # ---- 报告
    L = ["# 增量检验：新版 A 买点比同一天池子里随便买多赚吗？", "",
         f"区间 {dates[s0].date()} ~ {dates[-1].date()}。训练期 2017–2022，验证期 2023 至今。",
         "信号日收盘确认，第二天开盘买入（开盘涨停跳过）。**增量 = 信号股收益 − 同一天同一池子所有可买股票的平均收益**，"
         "大盘涨跌和信号扎堆的影响被对照组抵消。",
         "因子池：全市场池里按低波动（20日）+ 低换手（20日）+ 低 PB 三项百分位等权，每天排前 5% / 10% / 20% / 40%。",
         "95% 区间：按信号日算每天平均增量，再按季度整块重抽样 2000 次。**区间不跨 0 才算显著。**",
         "\"12周+20%止盈\"：收盘涨到 +20% 当天卖，否则拿满 12 周，信号股和对照组都扣 0.35% 成本（增量里成本相互抵消）。", "",
         "## 一、结论速览（12 周）", ""]

    def verdict(pk, hk):
        a = T[(T.pool == pk) & (T.hz == hk)].set_index("per")
        if not {"训练期", "验证期"} <= set(a.index):
            return "样本不足"
        tr, va = a.loc["训练期"], a.loc["验证期"]
        same = np.sign(tr.ex_day) == np.sign(va.ex_day)
        sig_ = lambda z: z.lo > 0 or z.hi < 0  # noqa: E731
        if same and tr.ex_day > 0 and sig_(tr) and sig_(va):
            return "**两段都显著为正 → 有增量**"
        if same and tr.ex_day > 0:
            return "两段为正，但不全显著 → 增量不确定"
        if same and tr.ex_day < 0:
            return "**两段都为负 → 买点反而更差**"
        return "两段方向相反 → 没有稳定增量"

    L += ["| 池子 | 训练期增量（按天） | 验证期增量（按天） | 判断 |", "| --- | --- | --- | --- |"]
    for pk in pools:
        a = T[(T.pool == pk) & (T.hz == "12周")].set_index("per")
        g = lambda p: f"{P(a.loc[p, 'ex_day'])}（{P(a.loc[p, 'lo'])} ~ {P(a.loc[p, 'hi'])}）" if p in a.index else "-"  # noqa: E731
        L.append(f"| {pk} | {g('训练期')} | {g('验证期')} | {verdict(pk, '12周')} |")

    L += ["", "## 二、各持有期明细", "",
          "信号股平均、对照组平均都是每笔平均；\"按天增量\"先算每个信号日的平均再对日子平均（主要看这一列）；"
          "\"跑赢对照\"= 信号股收益高于当天对照组平均的比例；\"自助>0\"= 重抽样里增量为正的比例。", ""]
    for pk in pools:
        L += [f"### {pk}", "",
              "| 持有 | 段 | 信号数 | 信号日数 | 信号股平均 | 对照组平均 | 每笔增量 | 按天增量 | 95% 区间 | 自助>0 | 跑赢对照 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for _, z in T[T.pool == pk].iterrows():
            L.append(f"| {z.hz} | {z.per} | {z.n} | {z.days} | {P(z.ret)} | {P(z.ctrl)} | {P(z.ex)} | **{P(z.ex_day)}** | "
                     f"{P(z.lo)} ~ {P(z.hi)} | {Q(z.ppos)} | {Q(z.beat)} |")
        L.append("")

    L += ["## 三、池子本身比全市场池多赚多少（不加任何买点）", "",
          "每 5 个交易日采样一次，池子内所有股票等权买入，对比全市场池等权，未扣成本。", "",
          "| 池子 | 持有 | 段 | 池子平均 | 全市场池平均 | 超额 | 95% 区间 | 自助>0 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for _, z in PL.iterrows():
        L.append(f"| {z.pool} | {z.hz} | {z.per} | {P(z.pool_ret)} | {P(z.univ_ret)} | **{P(z.ex)}** | "
                 f"{P(z.lo)} ~ {P(z.hi)} | {Q(z.ppos)} |")

    L += ["", "## 四、按市场状态（12 周，按天增量）", "",
          "信号日沪深300 过去 60 个交易日：上涨 ≥ +5%，下跌 ≤ −5%，其余震荡。信号少于 30 个不算。", "",
          "| 池子 | 段 | 上涨 | 震荡 | 下跌 |", "| --- | --- | --- | --- | --- |"]
    for pk in pools:
        for per in ["训练期", "验证期"]:
            cells = []
            for rg in ["上涨", "震荡", "下跌"]:
                z = RG[(RG.pool == pk) & (RG.per == per) & (RG.reg == rg)]
                cells.append("-" if z.empty or not np.isfinite(z.ex_day.iloc[0])
                             else f"{P(z.ex_day.iloc[0])}（{int(z.n.iloc[0])}）")
            L.append(f"| {pk} | {per} | " + " | ".join(cells) + " |")

    L += ["", "## 局限", "",
          "- 股票池不含已退市股，结果偏乐观；但增量是信号股与同池对照相减，这个偏差两边都有，影响较小。",
          "- 行业、股本用现在的数据近似；财务数据按法定披露截止日使用。",
          "- 止盈按收盘价判断、当天收盘卖出，实际可能略差。",
          f"- 用时 {time.time() - t0:.0f} 秒。"]
    out = ROOT / "reports" / "a2_increment.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
