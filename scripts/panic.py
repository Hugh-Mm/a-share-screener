"""恐慌抄底：大盘恐慌（股票池跌停 ≥ 50 家）后第二天开盘买，拿 10 个交易日。平时空仓。

事先定好的基准（不调参）：跌停 ≥ 50；因子池前 10%（低波动 + 低换手 + 低 PB）里随机挑 5 只；
一次买完；拿满 10 个交易日收盘卖；不设止损。其余都是和基准比较的变体，只看训练期挑，验证期核对。
  跌停家数：非 ST、上市满 120 天、20 日均成交额 ≥ 3000 万、流通市值 ≥ 10 亿的股票（含创业板）
  买入对象：不含创业板；开盘涨停买不进；一字跌停、停牌卖不出就顺延；T+1，止损止盈从买入次日起算
  持有期间再出信号不加仓（分批的变体除外），卖完才接下一次
  成本：佣金 0.025% × 2、印花税 0.05%、滑点 0.1% × 2；空仓现金不计利息；不按 100 股取整

    python scripts/panic.py
结果：reports/panic.md
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import small_account as sa  # noqa: E402
from anchor_vs_js import mix, stats  # noqa: E402
from screener import indicators as ind  # noqa: E402
from screener import sources, store  # noqa: E402

RUNS, N, TH, HOLD = 200, 5, 50, 10
G = {}


def P(x, nd=1):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def Q(x):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:.0f}%"


def account(args):
    """一次模拟：返回净值曲线、每次恐慌的账户收益 [(信号日, 收益)]、每笔收益。"""
    pool, hold, sl, tp, batch, seed = args
    O, C, H, L, T, LIM, sig = (G[k] for k in ("O", "C", "H", "L", "T", "LIM", "sig"))
    M, s0 = G["pools"][pool], G["s0"]
    n = len(C)
    rng = np.random.default_rng(seed)
    bc = G["bc"]
    kb = (1 + bc["slippage"]) * (1 + bc["commission"])
    ks = (1 - bc["slippage"]) * (1 - bc["commission"] - bc["stamp_tax"])
    cash, pos, curve = 1.0, {}, np.ones(n - s0)
    eps, legs, start, eq0, t0, due, orders = [], [], None, 1.0, None, None, []
    for d in range(s0, n):
        for budget in orders:                                  # 开盘买
            cand = np.flatnonzero(M[start] & T[d] & (O[d] < C[d - 1] * (1 + LIM[d] - 0.003)))
            cand = np.array([j for j in cand if j not in pos])
            if len(cand):
                k = min(N if batch == "one" else (N + 1) // 2 if not pos else N // 2, len(cand))
                for j in rng.choice(cand, size=k, replace=False):
                    pos[j] = [budget / k / (O[d, j] * kb), O[d, j], d]
                    cash -= budget / k
        orders = []
        for j in list(pos):                                    # 盘中止损止盈、到期收盘卖
            sh, op, bd = pos[j]
            if d == bd or not T[d, j]:
                continue
            if H[d, j] <= L[d, j] * 1.0001 and C[d, j] <= C[d - 1, j] * (1 - LIM[d, j] + 0.003):
                continue                                       # 一字跌停
            px = None
            if d > due:
                px = O[d, j]
            elif sl and L[d, j] <= op * (1 - sl):
                px = min(O[d, j], op * (1 - sl))
            elif tp and H[d, j] >= op * (1 + tp):
                px = max(O[d, j], op * (1 + tp))
            elif d == due:
                px = C[d, j]
            if px is not None:
                cash += sh * px * ks
                legs.append((t0, px * ks / (op * kb) - 1))
                del pos[j]
        eq = cash + sum(h[0] * C[d, j] for j, h in pos.items())
        curve[d - s0] = eq
        if t0 is not None and not pos and d > t0:              # 这一轮结束
            wait = batch != "one" and not second and d < due
            if not wait:
                eps.append((t0, eq / eq0 - 1))
                t0 = None
        if d + 1 >= n:
            break
        if t0 is None:
            if sig[d]:
                t0 = start = d
                eq0, due, second = eq, d + hold, batch == "one"
                orders = [eq if batch == "one" else eq * 0.6]
        elif not second:
            go = (batch == "day6" and d == t0 + 5) or (batch == "again" and sig[d] and d >= t0 + 3)
            if go and cash > 0:
                orders, start, second = [cash], d, True
                if batch == "again":
                    due = d + hold
    return curve, eps, legs


def ep_dates(sig, s0, n, hold):
    out, nxt = [], s0
    for t in np.flatnonzero(sig):
        if t >= nxt and t + hold < n:
            out.append(int(t))
            nxt = t + hold
    return out


def basket(ts, M, hold):
    """整篮子等权：次日开盘买，第 hold 天收盘卖，扣 0.3%。"""
    O, C, T, LIM = G["O"], G["C"], G["T"], G["LIM"]
    out = []
    for t in ts:
        j = np.flatnonzero(M[t] & T[t + 1] & (O[t + 1] < C[t] * (1 + LIM[t + 1] - 0.003)))
        out.append(np.mean(C[t + hold, j] / O[t + 1, j]) - 1 - 0.003 if len(j) else np.nan)
    return np.array(out)


def main():
    tt = time.time()
    D, w, _, _ = sa.prepare(extra=True)
    sa.G.update(D)
    dates, codes = D["dates"], list(w["close"].columns)
    n, m = D["C"].shape
    s0, sp = D["start_i"], int(dates.searchsorted(pd.Timestamp(sa.VALID[0])))
    c, v = w["close"], w["volume"]
    nm = store.read_meta("universe").set_index("code")["name"].reindex(codes).fillna("")
    not_st = ~(nm.str.upper().str.contains("ST") | nm.str.contains("退")).values
    cy = np.array([x[2:5] in ("300", "301", "302") for x in codes])
    LIM = np.broadcast_to(np.array([sources.limit_pct(x, "") for x in codes]), (n, m)).copy()
    LIM[np.ix_(dates < pd.Timestamp("2020-08-24"), cy)] = 0.10
    fac = store.read_meta("factors").set_index("code")["factor"].reindex(codes).values
    qfq = c / fac
    fmv = D["fund"]["float_mv"]
    amt = (v * 100 * qfq).rolling(20, min_periods=10).mean()
    U = ((c.notna().cumsum() > 120) & c.notna() & not_st & (amt >= 3e7) & (fmv >= 1e9)).values
    Uprev = np.vstack([U[:1] & False, U[:-1]])
    r = (c / ind.prev_valid(c) - 1).values
    ndt = (Uprev & (r <= -LIM + 0.003)).sum(1)
    C = D["C"]
    r5 = pd.DataFrame(C).pct_change(5, fill_method=None).where(U).rank(axis=1, pct=True).values
    buyable = ~cy[None]
    pools = {"low": D["pool"] & buyable, "all": U & buyable, "drop": U & buyable & (r5 <= 0.1)}
    rk = np.where(pools["low"], D["rank_n"], np.inf)
    pools["top5"] = pools["low"] & (np.argsort(np.argsort(rk, 1), 1) < N)
    G.update(O=D["O"], C=C, H=D["H"], L=w["low"].values, T=c.notna().values & (v.values > 0) & np.isfinite(D["O"]),
             LIM=LIM, sig=ndt >= TH, pools=pools, s0=s0, bc=D["bc"])
    sd = dates[s0:]
    print(f"准备 {time.time() - tt:.0f}s", flush=True)

    # ---- 1. 信号本身：整篮子
    ts = ep_dates(G["sig"], s0, n, HOLD)
    tr = np.array([t < sp for t in ts])
    seg = (("训练期", tr), ("验证期", ~tr))
    bl, ba = basket(ts, pools["low"], HOLD), basket(ts, pools["all"], HOLD)
    rng = np.random.default_rng(7)
    boot = lambda x: np.percentile(rng.choice(x, (5000, len(x))).mean(1), [2.5, 97.5])  # noqa: E731
    # 安慰剂：每年随机挑同样多的日子
    yr = dates.year.values
    allt = np.arange(s0, n - HOLD - 1)
    full = {k: np.full(n, np.nan) for k in ("low", "all")}
    for k in full:
        full[k][allt] = basket(allt, pools[k], HOLD)
    cnt = pd.Series(yr[ts]).value_counts()
    pl = {k: np.empty((3000, 2)) for k in full}
    for i in range(3000):
        pick = np.concatenate([rng.choice(allt[yr[allt] == y], size=q, replace=False) for y, q in cnt.items()])
        for k in full:
            pl[k][i] = [np.nanmean(full[k][pick[pick < sp]]), np.nanmean(full[k][pick[pick >= sp]])]
    L = ["# 恐慌抄底回测", "", f"区间 {sd[0].date()} ~ {sd[-1].date()}，训练期 2017–2022，验证期 2023 至今。", "",
         *__doc__.split("\n")[2:8], "", "## 一、信号本身（整篮子等权，不挑股）", "",
         "随机对照 = 每年随机挑同样多的日子买，重复 3000 次；\"超过随机\" = 恐慌日的平均收益比多少比例的随机结果好。", "",
         "| 买什么 | 段 | 次数 | 平均 | 95% 区间 | 赚钱次数 | 最差 | 去掉最好一次 | 随机日子平均 | 超过随机 |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, b, lab in (("low", bl, "因子池前 10%"), ("all", ba, "全部股票")):
        for i, (s, q) in enumerate(seg):
            x = b[q]
            lo, hi = boot(x)
            L.append(f"| {lab} | {s} | {len(x)} | **{P(x.mean(), 2)}** | {P(lo, 2)} ~ {P(hi, 2)} | {Q((x > 0).mean())} | {P(x.min())} "
                     f"| {P(np.sort(x)[:-1].mean(), 2)} | {P(pl[k][:, i].mean(), 2)} | {Q((pl[k][:, i] < x.mean()).mean())} |")
    L += ["", "门槛和持有天数的敏感性（因子池前 10% / 全部股票，平均每次；不用来挑参数，只看结论稳不稳）", "",
          "| 门槛 | 持有 | 训练期 次数 | 因子池 | 全部 | 验证期 次数 | 因子池 | 全部 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for th, h in [(30, 10), (50, 10), (80, 10), (100, 10), (150, 10), (50, 3), (50, 5), (50, 15), (50, 20)]:
        q = np.array(ep_dates(ndt >= th, s0, n, h))
        x, y = basket(q, pools["low"], h), basket(q, pools["all"], h)
        a = q < sp
        L.append(f"| ≥{th} 家 | {h} 天 | {a.sum()} | {P(x[a].mean(), 2)} | {P(y[a].mean(), 2)} | {(~a).sum()} | {P(x[~a].mean(), 2)} | {P(y[~a].mean(), 2)} |")
    print(f"信号 {time.time() - tt:.0f}s", flush=True)

    # ---- 2. 小账户
    V = {"基准：因子池随机 5 只，拿 10 天，不止损": ("low", HOLD, None, None, "one"),
         "换股：因子池排名最前 5 只": ("top5", HOLD, None, None, "one"),
         "换股：全部股票随机 5 只": ("all", HOLD, None, None, "one"),
         "换股：5 日跌最多 10% 里随机 5 只": ("drop", HOLD, None, None, "one"),
         "止损 5% 止盈 10%": ("low", HOLD, .05, .10, "one"),
         "止损 8% 止盈 16%，最多 20 天": ("low", 20, .08, .16, "one"),
         "不止损，止盈 10%": ("low", HOLD, None, .10, "one"),
         "分批：先 6 成，第 6 天再 4 成": ("low", HOLD, None, None, "day6"),
         "分批：先 6 成，再恐慌才加 4 成": ("low", HOLD, None, None, "again"),
         "跌最多 + 止损 5% 止盈 10%": ("drop", HOLD, .05, .10, "one")}
    L += ["", f"## 二、5 只小账户（随机挑股 {RUNS} 次）", "",
          "年化、回撤是中位；括号是差运气（10%）。每次 = 每次恐慌的账户收益；盈亏比 = 平均赚 / 平均亏（按次）。", "",
          "| 做法 | 训练年化 | 验证年化 | 全程年化 | 最大回撤 | 训练 每次 / 赚钱次数 / 盈亏比 | 验证 每次 / 赚钱次数 / 盈亏比 | 每笔胜率 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    curves = {}
    with mp.get_context("fork").Pool(4) as pool:
        for lab, a in V.items():
            rs = pool.map(account, [(*a, s) for s in range(1 if a[0] == "top5" else RUNS)], chunksize=10)
            es = [pd.Series(x[0], index=sd) for x in rs]
            S = pd.DataFrame([stats(e) for e in es])
            curves[lab] = es
            cell = []
            for f in (lambda t: t < sp, lambda t: t >= sp):
                x = np.array([z for q in rs for t, z in q[1] if f(t)])
                cell.append(f"{P(x.mean(), 2)} / {Q((x > 0).mean())} / {x[x > 0].mean() / -x[x <= 0].mean():.2f}")
            lg = np.array([z for q in rs for _, z in q[2]])
            L.append(f"| {lab} | {P(S.train.median())} | {P(S.valid.median())} | **{P(S.cagr.median())}**（{P(S.cagr.quantile(.1))}） "
                     f"| {P(S.mdd.median())} | {cell[0]} | {cell[1]} | {Q((lg > 0).mean())} |")
            print(L[-1], flush=True)
        js = [pd.Series(x[0], index=sd) for x in pool.map(sa.run_one, [("a2", 5, s) for s in range(RUNS)], chunksize=10)]
    print(f"小账户 {time.time() - tt:.0f}s", flush=True)

    # ---- 3. 和净水回踩搭配
    base = curves[next(iter(V))]
    flat = pd.Series(1.0, index=sd)
    L += ["", "## 三、和净水回踩（5 只）搭配，资金分开、每月再平衡（中位）", "",
          "| 组合 | 训练年化 | 验证年化 | 全程年化 | 最大回撤 | 夏普 |", "| --- | --- | --- | --- | --- | --- |"]
    for lab, es in {"净水回踩 100%": js, "净水 80% + 现金 20%": [mix(a, flat, .8) for a in js],
                    "净水 80% + 恐慌抄底 20%": [mix(a, b, .8) for a, b in zip(js, base)],
                    "净水 60% + 现金 40%": [mix(a, flat, .6) for a in js],
                    "净水 60% + 恐慌抄底 40%": [mix(a, b, .6) for a, b in zip(js, base)]}.items():
        S = pd.DataFrame([stats(e) for e in es]).median()
        L.append(f"| {lab} | {P(S.train)} | {P(S.valid)} | **{P(S.cagr)}** | {P(S.mdd)} | {S.sharpe:.2f} |")
    cor = np.median([a.pct_change().corr(b.pct_change()) for a, b in zip(js, base)])
    L += ["", f"日收益相关性（中位）：{cor:.2f}"]

    L += ["", "## 四、每一次恐慌（基准规则，整篮子）", "", "| 信号日 | 跌停家数 | 因子池前 10% | 全部股票 | 全部股票途中最低 |", "| --- | --- | --- | --- | --- |"]
    for t, x, y in zip(ts, bl, ba):
        j = pools["all"][t] & G["T"][t + 1]
        lo = min(np.nanmean(C[t + h, j] / G["O"][t + 1, j]) - 1 for h in range(1, HOLD + 1))
        L.append(f"| {dates[t].date()} | {ndt[t]} | {P(x)} | {P(y)} | {P(lo)} |")
    L += ["", "## 局限", "", "- 只有约 50 次恐慌，2020-02 和 2024-02 两次大反弹影响很大。",
          "- 跌停 50 家的门槛和 10 天的持有期来自之前对同一段数据的初步观察，验证期不算完全没看过。",
          "- 不含已退市股；股本用现在的数值近似；ST 按现在的名称判断；不按 100 股取整。"]
    (ROOT / "reports" / "panic.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"完成 {time.time() - tt:.0f}s")


if __name__ == "__main__":
    main()
