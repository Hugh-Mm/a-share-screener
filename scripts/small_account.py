"""小账户真实性测试：只拿 5 只或 10 只股票时，结果有多大的运气成分。

三种做法，每种用 5 只、10 只各跑 RUNS 次。每次"挑哪几只"随机，模拟交易者在候选里自己挑：
  池子直接买   因子池前 10%（低波动+低换手+低PB）里随机挑，买入后涨到 +20%（收盘）或满 12 周卖出
  池子+周线向上 只在因子池前 10% 里周线向上的股票中随机挑，卖法同上
  池子+新版A   只在因子池前 10% 出现新版 A 信号时买（当天信号里随机挑），卖法同上；没信号就空着
  因子组合周调 每周最后一个交易日按三因子排名，持有的只要还在前 3N 名就不卖，空位从前 3N 名里随机补

共同规则：收盘决定，第二天开盘成交；开盘涨停买不进、一字跌停卖不出、停牌不能交易；
每只目标仓位 = 总资产 ÷ N；佣金 0.025%×2、印花税 0.05%、滑点 0.1%×2。
不按 100 股取整（账户 20 万以上影响很小）。

    python scripts/small_account.py
结果：reports/small_account.md
"""
from __future__ import annotations

import multiprocessing as mp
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

warnings.filterwarnings("ignore", message="Mean of empty slice")
START = "2017-01-01"
TRAIN = ("2017-01-01", "2022-12-31")
VALID = ("2023-01-01", "2099-12-31")
RUNS = 200
POOL_PCT = 0.10
TP, HOLD = 0.20, 60
G = {}          # 子进程共享（fork）


def prepare(extra: bool = False):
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

    names = uni.reindex(codes).fillna("")
    not_st = ~(names.str.upper().str.contains("ST") | names.str.contains("退")).values
    float_mv = fund["float_mv"]
    elig = c.notna().cumsum() >= 60
    univ = elig & c.notna() & not_st & (res["amt20"] >= 3e7) & (float_mv >= 1e9)
    univ = univ & ~fund["unlock_bad"].fillna(False) & ~(fund["loss_streak"] >= 4).fillna(False)
    r = c / ind.prev_valid(c) - 1
    vol20 = r.rolling(20, min_periods=15).std()
    turn20 = (v * 100 * qfq / float_mv).rolling(20, min_periods=10).mean()
    fin = fundpanel._read("fin_q").dropna(subset=["equity"]).copy()
    fin["avail"] = fin["period"].map(fundpanel.avail_date)
    equity = fundpanel._asof_wide(fin, "equity", dates, codes)
    bp = equity / (qfq * shares["total_shares"].reindex(codes).values)
    pct = None
    for x, d in [(vol20, -1), (turn20, -1), (bp, +1)]:
        p = x.where(univ).rank(axis=1, pct=True)
        p = 1 - p if d < 0 else p
        pct = p if pct is None else pct + p
    comp = (pct / 3).where(univ)
    rank_n = comp.rank(axis=1, ascending=False).values.astype(np.float32)       # 1 = 最好
    rank_p = comp.rank(axis=1, ascending=False, pct=True).values
    pool = univ.values & (rank_p <= POOL_PCT)
    a2 = res["buy_A2"].fillna(False).values & pool
    trend = pool & res["trend"].fillna(False).values & res["filt"].fillna(False).values

    lim = np.array([sources.limit_pct(x, uni.get(x, "")) for x in codes])
    wk = dates.to_period("W-FRI")
    is_last = np.r_[wk[1:] != wk[:-1], True]
    D = dict(dates=dates, O=w["open"].values, C=c.ffill().values, H=w["high"].values, lim=lim,
                pool=pool, a2=a2, trend=trend, rank_n=rank_n, is_last=is_last, bc=cfg["backtest"],
                start_i=int(dates.searchsorted(pd.Timestamp(START))), idx=idx.reindex(dates).ffill().values)
    if extra:
        D["univ_df"], D["turn20_df"], D["fund"] = univ, turn20, fund
        return D, w, res, cfg
    return D


def run_one(args):
    """一次模拟，返回净值曲线（从 start_i 起）。"""
    mode, N, seed = args
    D = G
    O, C, H, lim = D["O"], D["C"], D["H"], D["lim"]
    slip, comm, stamp = D["bc"]["slippage"], D["bc"]["commission"], D["bc"]["stamp_tax"]
    n = C.shape[0]
    rng = np.random.default_rng(seed)
    cash = 1.0
    hold = {}               # j -> [股数, 买入价(未含滑点), 买入日]
    sells, buys = set(), []
    curve = np.empty(n - D["start_i"])
    ntrade = 0
    expo = np.empty(n - D["start_i"])
    for d in range(D["start_i"], n):
        # 1) 开盘：先卖后买
        for j in list(sells):
            op, pv = O[d, j], C[d - 1, j]
            if not np.isfinite(op) or (np.isfinite(pv) and H[d, j] <= pv * (1 - lim[j] + 0.003)):
                continue
            sh = hold.pop(j)[0]
            cash += sh * op * (1 - slip) * (1 - comm - stamp)
            sells.discard(j)
        if buys:
            eq = cash + sum(h[0] * C[d - 1, j] for j, h in hold.items())
            per = eq / N
            for j in buys:
                if len(hold) >= N or j in hold:
                    continue
                op, pv = O[d, j], C[d - 1, j]
                if not np.isfinite(op) or (np.isfinite(pv) and op >= pv * (1 + lim[j] - 0.003)):
                    continue
                amt = min(per, cash / (1 + comm))
                if amt < per * 0.5:
                    break
                px = op * (1 + slip)
                hold[j] = [amt / px, op, d]
                cash -= amt * (1 + comm)
                ntrade += 1
            buys = []
        # 2) 收盘：盯市
        mv = sum(h[0] * C[d, j] for j, h in hold.items())
        curve[d - D["start_i"]] = cash + mv
        expo[d - D["start_i"]] = mv / (cash + mv)
        if d + 1 >= n:
            break
        # 3) 收盘后决定明天的买卖
        if mode != "weekly":
            for j, h in hold.items():
                if j in sells:
                    continue
                if C[d, j] / h[1] - 1 >= TP or d - h[2] >= HOLD - 1:
                    sells.add(j)
            free = N - (len(hold) - len(sells))
            if free > 0:
                cand = np.nonzero(D[mode][d])[0]
                cand = [j for j in cand if j not in hold]
                if cand:
                    k = min(free, len(cand))
                    if D.get("prio") is not None:          # 按优先顺序取，不随机（和网页名单一致）
                        buys = sorted(cand, key=lambda j: D["prio"][d, j])[:k]
                    else:
                        buys = list(rng.choice(cand, size=k, replace=False))
        else:   # 每周调仓
            if D["is_last"][d]:
                rk = D["rank_n"][d]
                for j in hold:
                    if not (rk[j] <= 3 * N):
                        sells.add(j)
                free = N - (len(hold) - len(sells))
                if free > 0:
                    cand = [j for j in np.nonzero(rk <= 3 * N)[0] if j not in hold]
                    if cand:
                        buys = list(rng.choice(cand, size=min(free, len(cand)), replace=False))
    return curve, ntrade, expo.mean()


def yearly(cv, dates):
    e = pd.Series(cv, index=dates)
    y = e.groupby(e.index.year).last()
    prev = pd.concat([pd.Series([e.iloc[0]], index=[y.index[0] - 1]), y]).shift(1).iloc[1:]
    return y / prev - 1


def seg_cagr(e: pd.Series, lo, hi):
    x = e[(e.index >= pd.Timestamp(lo)) & (e.index <= pd.Timestamp(hi))]
    if len(x) < 20:
        return np.nan
    yrs = (x.index[-1] - x.index[0]).days / 365.25
    return (x.iloc[-1] / x.iloc[0]) ** (1 / yrs) - 1


def summarize(curves, dates):
    rows = []
    roll = []
    for cv in curves:
        e = pd.Series(cv, index=dates)
        yrs = (e.index[-1] - e.index[0]).days / 365.25
        y = e.groupby(e.index.year).last()
        prev = pd.concat([pd.Series([e.iloc[0]], index=[y.index[0] - 1]), y]).shift(1).iloc[1:]
        yr = y / prev - 1
        r1 = (e / e.shift(244) - 1).dropna()
        roll.append(r1.values[::5])
        rows.append(dict(total=e.iloc[-1] / e.iloc[0] - 1, cagr=(e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1,
                         train=seg_cagr(e, *TRAIN), valid=seg_cagr(e, *VALID),
                         mdd=(e / e.cummax() - 1).min(), worst_year=yr.min(), worst_1y=r1.min(),
                         valid_total=e[e.index >= pd.Timestamp(VALID[0])].iloc[-1] / e[e.index >= pd.Timestamp(VALID[0])].iloc[0] - 1))
    return pd.DataFrame(rows), np.concatenate(roll)


def main():
    t0 = time.time()
    G.update(prepare())
    dates = G["dates"][G["start_i"]:]
    print(f"准备 {time.time() - t0:.0f}s", flush=True)
    modes = {"pool": "池子直接买（前10%，20%止盈/12周）", "trend": "池子+周线向上（前10%，20%止盈/12周）",
             "a2": "池子+新版A（前10%，20%止盈/12周）",
             "weekly": "三因子周调（前3N名内随机补）"}
    out = {}
    with mp.get_context("fork").Pool(4) as pool:
        for mk in modes:
            for N in (5, 10):
                rs = pool.map(run_one, [(mk, N, s) for s in range(RUNS)])
                curves = [r[0] for r in rs]
                trades = np.mean([r[1] for r in rs])
                yrs = (dates[-1] - dates[0]).days / 365.25
                df, roll = summarize(curves, dates)
                out[(mk, N)] = dict(df=df, roll=roll, tpy=trades / yrs, expo=np.mean([r[2] for r in rs]),
                                    years=pd.DataFrame([yearly(c, dates) for c in curves]))
                print(f"{modes[mk]} {N}只：中位年化 {df.cagr.median():+.1%}  {time.time() - t0:.0f}s", flush=True)

    # 基准
    ix = pd.Series(G["idx"][G["start_i"]:], index=dates)
    bdf, broll = summarize([ix.values], dates)

    def P(x, nd=1):
        return "-" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"

    def Q(x):
        return "-" if x is None or not np.isfinite(x) else f"{x * 100:.0f}%"

    q = lambda s, p: s.quantile(p)  # noqa: E731
    L = ["# 小账户真实性测试：只拿 5 只或 10 只", "",
         f"区间 {dates[0].date()} ~ {dates[-1].date()}，每种做法随机挑股跑 {RUNS} 次。训练期 2017–2022，验证期 2023 至今。",
         "收盘决定、第二天开盘成交；开盘涨停买不进、一字跌停卖不出；每只目标仓位 = 总资产 ÷ N；成本已扣。",
         "\"差运气 / 中位 / 好运气\" = 200 次里排在 10% / 50% / 90% 位置的结果。", "",
         "做法：",
         "- **池子直接买**：因子池前 10%（低波动 + 低换手 + 低 PB）里随机挑，涨到 +20%（收盘）或满 12 周卖出，空位马上补。",
         "- **池子 + 周线向上**：只在因子池前 10% 里、周线向上的股票中随机挑（新版 A 的第一条），卖法同上；没有就拿现金。",
         "- **池子 + 新版 A**：只在因子池前 10% 出现新版 A 信号时买，卖法同上；没信号就拿现金。",
         "- **三因子周调**：每周按三因子排名，持有的还在前 3N 名就不卖，空位从前 3N 名里随机补。", "",
         "## 一、年化收益（全程）", "",
         "| 做法 | 持仓 | 差运气 | 中位 | 好运气 | 10 年亏钱的比例 | 每年交易笔数 | 平均仓位 |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (mk, N), x in out.items():
        s = x["df"]
        L.append(f"| {modes[mk]} | {N} 只 | {P(q(s.cagr, .1))} | **{P(q(s.cagr, .5))}** | {P(q(s.cagr, .9))} | "
                 f"{Q((s.total < 0).mean())} | {x['tpy']:.0f} | {Q(x['expo'])} |")
    L.append(f"| 沪深300（不含分红，约少 2%/年） | - | - | {P(bdf.cagr.iloc[0])} | - | - | - | 100% |")

    L += ["", "## 二、训练期 / 验证期年化（中位，括号里是差运气 ~ 好运气）", "",
          "| 做法 | 持仓 | 训练期 | 验证期 | 验证期亏钱的比例 |", "| --- | --- | --- | --- | --- |"]
    for (mk, N), x in out.items():
        s = x["df"]
        L.append(f"| {modes[mk]} | {N} 只 | {P(q(s.train, .5))}（{P(q(s.train, .1))} ~ {P(q(s.train, .9))}） | "
                 f"{P(q(s.valid, .5))}（{P(q(s.valid, .1))} ~ {P(q(s.valid, .9))}） | {Q((s.valid_total < 0).mean())} |")
    L.append(f"| 沪深300 | - | {P(bdf.train.iloc[0])} | {P(bdf.valid.iloc[0])} | - |")

    L += ["", "## 三、风险：最大回撤、最差一年、任意持有一年", "",
          "\"任意持有一年\"：所有模拟里，随便哪天开始拿满一年的收益分布。", "",
          "| 做法 | 持仓 | 最大回撤（中位 / 差运气） | 最差自然年（中位 / 差运气） | 任意一年：亏钱概率 | 任意一年：差的 10% | 任意一年：最差 |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for (mk, N), x in out.items():
        s, rl = x["df"], x["roll"]
        L.append(f"| {modes[mk]} | {N} 只 | {P(q(s.mdd, .5))} / {P(q(s.mdd, .1))} | "
                 f"{P(q(s.worst_year, .5))} / {P(q(s.worst_year, .1))} | {Q((rl < 0).mean())} | "
                 f"{P(np.quantile(rl, .1))} | {P(rl.min())} |")
    L.append(f"| 沪深300 | - | {P(bdf.mdd.iloc[0])} | {P(bdf.worst_year.iloc[0])} | {Q((broll < 0).mean())} | "
             f"{P(np.quantile(broll, .1))} | {P(broll.min())} |")

    yrs_ = sorted(set(dates.year))
    L += ["", "## 四、逐年收益（中位）", "", "| 做法 | 持仓 | " + " | ".join(map(str, yrs_)) + " |",
          "| --- | --- |" + " --- |" * len(yrs_)]
    for (mk, N), x in out.items():
        L.append(f"| {modes[mk]} | {N} 只 | " + " | ".join(P(x["years"][y].median()) for y in yrs_) + " |")
    by = yearly(ix.values, dates)
    L.append("| 沪深300 | - | " + " | ".join(P(by[y]) for y in yrs_) + " |")

    L += ["", "## 局限", "",
          "- 股票池不含已退市股，结果偏乐观；行业、股本用现在的数据近似。",
          "- 不按 100 股取整；滑点按 0.1% 估计，小盘股实际可能更高。",
          "- \"随机挑\"代表没有额外判断力的交易者；真实挑选可能更好也可能更差。",
          f"- 用时 {time.time() - t0:.0f} 秒。"]
    p = ROOT / "reports" / "small_account.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
