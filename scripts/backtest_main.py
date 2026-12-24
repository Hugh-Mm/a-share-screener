"""三个主策略（静水回踩、独立思考、压舱石）和三策略组合的回测，给网页"回测"页用。

规则和 reports/best_grid.md 选定的一致，数字和选股策略页的卡片相同：
  静水回踩  5 只，信号多时随机挑，跑 200 次取中位；收盘涨 25% 或满 60 个交易日，第二天开盘卖
  独立思考  跌停 ≥ 50 家或 5 日累计跌 ≥ 5% 时，第二天开盘买打分前 5 名，拿 10 个交易日
  压舱石    120 日换手最低的 3 只，跌出前 9 名才换，每 4 周调仓；从哪一周开始有 4 种可能，取中间值，逐笔列的是第 1 种
  三策略组合 资金平分成 3 份，每年重新平分一次；压舱石轮流用 4 个起始周，跑 200 次取中位
  两策略组合 去掉静水回踩，只有独立思考和压舱石两份，其他一样
成本都按佣金 0.025%×2、印花税 0.05%、滑点 0.1%×2。
2026-12-23 起正式结果用 `python scripts/oos_test.py publish` 生成：放回 2017 年以来退市的股票，也不再用"现在的名字"排除 ST（那是偷看未来）。
直接跑本文件得到的是旧口径（没有退市股、按现在的名字排除 ST），独立思考会虚高约 8 个点。
"换一换条件"只看结果稳不稳，不用来改规则（规则冻结到 2027-06-22）。

要先有两个缓存（目录由环境变量 COMBO_CACHE 指定，合计约 3.5GB，所以不放在云端的回测工作流里跑）：
    python scripts/best_grid.py prep && python scripts/short_factors.py prep
    python scripts/backtest_main.py
结果：reports/backtest_main.json、reports/backtest_main.md
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import backtest as bt  # noqa: E402
import small_account as sa  # noqa: E402
from anchor_vs_js import stats  # noqa: E402

BASE = Path(os.environ.get("COMBO_CACHE", tempfile.gettempdir()))
RUNS, RUNS_TEST = 200, 60
HELD = "还拿着"
np.seterr(all="ignore")
G = {}
OOS = None            # 2011–2016 样本外结果，由 oos_test.py publish 填


def summ(cv, d, **kw):
    """cv：一条或多条净值曲线，取中位；返回 (摘要, 逐年, 年化居中的那条)。"""
    cv = [np.asarray(x, float) for x in cv]
    q = pd.DataFrame([stats(pd.Series(x, index=d)) for x in cv])
    z = q.median()
    mid = cv[int((q["cagr"] - z["cagr"]).abs().values.argmin())]
    s = {k: bt.r4(z[k], 6) for k in ("cagr", "train", "valid", "mdd", "sharpe")} | {"total": bt.r4(mid[-1] / mid[0] - 1)}
    y = pd.DataFrame([sa.yearly(x, d) for x in cv]).median()
    return s | kw, {int(a): bt.r4(b) for a, b in y.items()}, mid


def grp(t, by):
    return [{"k": str(k), "n": len(g), "win": bt.r4((g["ret"] > 0).mean()), "avg": bt.r4(g["ret"].mean())} for k, g in t.groupby(by, sort=True) if len(g)]


def block(key, name, res, d, t=None, **kw):
    s, y, c = res
    o = {"key": key, "name": name, "summary": s, "yearly": y, "equity": [bt.r4(x) for x in c], **kw}
    if t is not None:
        day = t.groupby("signal")["ret"].mean()                        # 先按信号日平均，再平均：信号扎堆的日子不会占太大比重
        o |= {"trade_stats": {k: bt.r4(v) for k, v in bt.trade_stats(t).items()} | {"信号日": len(day), "按信号日平均": bt.r4(day.mean())}, "by_year": grp(t, pd.to_datetime(t["signal"]).dt.year)}
    return o


# ---------------------------------------------------------------- 静水回踩、压舱石
def _js(a):
    drop, pct, runs = a
    K = G["K"]
    S = K["filt"] & (K["rp"] <= pct)
    for k in G["conds"]:
        if k != drop:
            S = S & K["comp"][k]
    sa.G["S"] = S
    r = [sa.run_one(("S", 5, i)) for i in range(runs)]
    return S if runs == RUNS else None, [x[0] for x in r], float(np.mean([x[1] for x in r])), int(S[G["s0"]:].sum())


def _an(off):
    from factor_portfolio import simulate
    K, rec = G["K"], {}
    D, s0 = K["D"], G["s0"]
    rb = [i for i in range(s0 - 1, len(D["dates"]) - 1) if D["is_last"][i]][off::4]
    u = K["univ"][rb] & ~K["lossy"][rb]
    s = pd.DataFrame(np.where(u, -K["turn"][120][rb], np.nan)).rank(axis=1, pct=True)
    cv, _ = simulate(D["O"], D["C"], D["H"], D["lim"], s, rb, 3, 3, D["bc"], s0, record=rec)
    return cv, rec


def an_trades(rec, D, codes=None):
    """由每次调仓后的持仓还原每笔买卖。"""
    bc, n, op, out = D["bc"], len(D["dates"]), {}, []
    kb, ks = (1 + bc["slippage"]) * (1 + bc["commission"]), (1 - bc["slippage"]) * (1 - bc["commission"] - bc["stamp_tax"])
    add = lambda j, e, px, i, why: out.append({"signal": D["dates"][e - 1], "ret": px * ks / (D["O"][e, j] * kb) - 1, "hold": i - e, "reason": why, "code": codes[j] if codes else j, "buy": f"{D['dates'][e]:%Y-%m-%d}", "sell": f"{D['dates'][i]:%Y-%m-%d}" if why != HELD else ""})  # noqa: E731
    for i in sorted(rec):
        for j in [j for j in op if j not in rec[i]]:
            add(j, op.pop(j), D["O"][i, j], i, "跌出前 9 名")
        for j in rec[i]:
            op.setdefault(j, i)
    for j, e in op.items():
        add(j, e, D["C"][n - 1, j], n - 1, HELD)
    return pd.DataFrame(out)


def part1():
    import best_grid as bg
    K = pd.read_pickle(BASE / "best.pkl")
    D = K["D"]
    s0, dates = D["start_i"], D["dates"]
    d, yrs = dates[s0:], (dates[-1] - dates[s0]).days / 365.25
    G.update(K=K, s0=s0, conds=[k for k in bg.COND if k != "60线"])
    sa.G.update(D)
    sa.TP, sa.HOLD = .25, 60
    names = {"周线": "周线向上", "碰10": "近 5 日碰到 10 日线", "RSI": "RSI 最低值 35~55", "缩量": "回调缩量", "过昨高": "收盘高于昨日最高", "站回5": "站回 5 日线", "量比": "量比 > 1.2"}
    jobs = [(None, .10, RUNS)] + [(k, .10, RUNS_TEST) for k in G["conds"]] + [(None, p, RUNS_TEST) for p in (.05, .15, .20)]
    with mp.get_context("fork").Pool(4) as p:
        R = p.map(_js, jobs, chunksize=1)
        A = p.map(_an, range(4), chunksize=1)
    S, cv, nb, ns = R[0]
    lab = ["去掉：" + names[k] for k in G["conds"]] + [f"因子池改成前 {p:.0%}" for p in (.05, .15, .20)]
    vary = [{"name": x, **summ(r[1], d, n_year=bt.r4(r[3] / yrs, 1), buys_year=bt.r4(r[2] / yrs, 1))[0]} for x, r in zip(lab, R[1:])]
    ti, ji = np.nonzero(S[s0:])
    z = np.zeros_like(D["C"])
    ex = {"take_profit": .25, "max_hold": 59, "death_cross": False}                 # 引擎的 held 从买入次日起数
    tr = pd.DataFrame(bt.simulate_trades([(t + s0, j, 0) for t, j in zip(ti, ji)], list(K["codes"]), (D["O"], D["H"], D["H"], D["C"], z, z, z, z), D["lim"], ex, D["bc"], dates))
    closes = {j: D["C"][:, j] for j in np.unique(ji)}
    got = pd.DataFrame([(len(x), x["ret"].mean()) for x in (bt.portfolio(tr, closes, dates, 5, s0, "random", i)[1] for i in range(40))]).median()       # 账户里真正买到的
    busy = tr[tr.groupby("signal")["ret"].transform("size") > 4]["ret"]
    js = block("JS", "静水回踩", summ(cv, d, n_year=bt.r4(ns / yrs, 1), buys_year=bt.r4(nb / yrs, 1)), d, tr, by_reason=grp(tr, "reason"), vary=vary,
               acct={"n": int(got[0]), "avg": bt.r4(got[1])}, busy={"n": len(busy), "avg": bt.r4(busy.mean())})
    ta = an_trades(A[0][1], D, list(K["codes"]))
    from screener import store
    nm = store.read_meta("universe").set_index("code")["name"]
    lst = [{"code": x.code, "name": nm.get(x.code, x.code), "buy": x.buy, "sell": x.sell, "hold": int(x.hold), "ret": bt.r4(x.ret)} for x in ta.sort_values("buy").itertuples()]
    ny = lambda rec: bt.r4(len(an_trades(rec, D)) / yrs, 1)  # noqa: E731
    # 主数字取 4 个起始周的中间值；2026-12-24 以前用的是第 1 个起始周，恰好是 4 个里最好的，偏高约 2 个点
    an = block("AN", "压舱石", summ([a[0] for a in A], d, n_year=None, buys_year=bt.r4(float(np.mean([ny(a[1]) for a in A])), 1)), d, ta, by_reason=grp(ta, "reason"), trades=lst,
               vary=[{"name": f"第 {i + 1} 个起始周", **summ([A[i][0]], d, n_year=None, buys_year=ny(A[i][1]))[0]} for i in range(4)])
    return d, js, an, cv, [a[0] for a in A]


# ---------------------------------------------------------------- 独立思考
def part2(d):
    import panic as pn
    from screener import fundpanel, store
    K = pd.read_pickle(BASE / "short_cache.pkl")
    dates, codes, n = K["dates"], K["codes"], len(K["dates"])
    s0 = int(dates.searchsorted(d[0]))
    assert (dates[s0:] == d).all()
    ndt, m5 = K["ndt"], pd.Series(np.log1p(np.nan_to_num(K["mk"]))).rolling(5).sum().values
    ts = np.flatnonzero(((ndt >= 50) | (m5 <= -.04)) & (np.arange(n) >= s0))
    # 打分和实盘 screener/duli.py 一样：先去掉静水回踩的因子池，再排名；最后剔除亏损、蓝筹行业
    U = (K["U"] & ~K["js"])[ts]
    C = pd.DataFrame(K["C"].astype(np.float64))
    fin = fundpanel._read("fin_q").sort_values(["code", "period"]).copy()
    fin["avail"] = fin.period.map(fundpanel.avail_date)
    fin["yoy"] = fin.dedt_q - fin.groupby("code").dedt_q.shift(4)
    yoy = fundpanel._asof_wide(fin.dropna(subset=["yoy"]), "yoy", dates, codes).values[ts]
    fac = store.read_meta("factors").set_index("code")["factor"].reindex(codes).values
    tmv = (C.values[ts] / fac) * store.read_meta("shares").set_index("code").total_shares.reindex(codes).values
    rk = lambda x: pd.DataFrame(np.where(U, x, np.nan)).rank(axis=1, pct=True).fillna(.5).values  # noqa: E731
    sc = rk(yoy / tmv) + (1 - rk((C / C.shift(20) - 1).values[ts])) + (1 - rk((C / C.shift(60) - 1).values[ts]))
    top = np.argsort(-np.where(U & ~K["lossy"][ts] & ~K["blue"][ts], sc, -np.inf), axis=1, kind="stable")[:, :20]
    bc = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["backtest"]
    pn.G.update(O=K["O"], C=K["C"], H=K["H"], L=K["L"], T=K["T"] & np.isfinite(K["O"]), LIM=K["LIM"], s0=s0, bc=bc)

    def run(sig, k=5, runs=1):
        M = np.zeros(K["C"].shape, bool)
        M[ts[:, None], top[:, :k]] = True
        pn.G.update(pools={"m": M}, sig=sig)
        return [pn.account(("m", 10, None, None, "one", i)) for i in range(runs)]
    yrs = (d[-1] - d[0]).days / 365.25
    full = (ndt >= 50) | (m5 <= -.05)
    one = lambda r: summ([x[0] for x in r], d, n_year=bt.r4(len(r[0][2]) / yrs, 1), buys_year=bt.r4(len(r[0][2]) / yrs, 1))  # noqa: E731
    r = run(full)
    t = pd.DataFrame([{"signal": dates[i], "ret": x, "hold": 10, "reason": "跌停和累计跌幅都达到" if ndt[i] >= 50 and m5[i] <= -.05 else "只有跌停 ≥ 50 家" if ndt[i] >= 50 else "只有 5 日累计跌 ≥ 5%"} for i, x in r[0][2]])
    vary = [{"name": "只看跌停 ≥ 50 家", **one(run(ndt >= 50))[0]}] + [{"name": f"“5 日累计跌 5%”改成 {-x:.0%}", **one(run((ndt >= 50) | (m5 <= x)))[0]} for x in (-.04, -.06, -.07)]
    vary.append({"name": "从前 20 名里随机买 5 只", **one(run(full, 20, 40))[0]})
    ep = pd.Series([x for _, x in r[0][1]])
    return block("DL", "独立思考", one(r), d, t, by_reason=grp(t, "reason"), vary=vary, rounds={"n": len(ep), "win": bt.r4((ep > 0).mean()), "avg": bt.r4(ep.mean())}), r[0][0]


def combo(d, js, dl, an):
    """资金平分（三份；js=None 时只有独立思考和压舱石两份），每年第一个交易日重新平分，调仓按 0.15% 单边算成本。"""
    R = lambda c: np.r_[0, np.asarray(c, float)[1:] / np.asarray(c, float)[:-1] - 1]  # noqa: E731
    new, rd, out = np.r_[False, d.year[1:] != d.year[:-1]], R(dl), []
    for i, a in enumerate(js or [None] * len(an)):
        M, o = np.array(([] if a is None else [R(a)]) + [rd, R(an[i % 4])]).T, np.empty(len(d))
        k = M.shape[1]
        v = np.ones(k) / k
        for t in range(len(d)):
            if new[t]:
                T = v.sum()
                v = np.ones(k) * (T - np.abs(v - T / k).sum() * .0015) / k
            v = v * (1 + M[t])
            o[t] = v.sum()
        out.append(o)
    return out


def main():
    t0 = time.time()
    d, js, an, jc, ac = part1()
    print(f"静水回踩、压舱石 {time.time() - t0:.0f}s", flush=True)
    G.clear()
    sa.G.clear()
    dl, dc = part2(d)
    print(f"独立思考 {time.time() - t0:.0f}s", flush=True)
    mx = block("MX", "三策略组合", summ(combo(d, jc, dc, ac), d, n_year=None, buys_year=bt.r4(sum(x["summary"]["buys_year"] for x in (js, dl, an)), 1)), d)
    m2 = block("M2", "两策略组合", summ(combo(d, None, dc, ac), d, n_year=None, buys_year=bt.r4(sum(x["summary"]["buys_year"] for x in (dl, an)), 1)), d)
    out = {"period": [str(d[0].date()), str(d[-1].date())], "runs": RUNS, "equity_dates": [x.strftime("%Y-%m-%d") for x in d], "strategies": [mx, m2, js, dl, an], **({"oos": OOS, "delisted": True} if OOS else {})}
    f = ROOT / "reports" / "backtest_main.json"
    f.write_text(json.dumps(out, ensure_ascii=False, default=float, separators=(",", ":")), encoding="utf-8")
    pc = bt.pc
    head = ["| 方案 | 年化 | 2017–2022 | 2023 至今 | 最大回撤 | 夏普 |", "| --- | --- | --- | --- | --- | --- |"]
    line = lambda n, x: f"| {n} | {pc(x['cagr'])} | {pc(x['train'])} | {pc(x['valid'])} | {pc(x['mdd'], 0)} | {x['sharpe']:.2f} |"  # noqa: E731
    L = [f"# 三个主策略和组合的回测 {out['period'][0]} ~ {out['period'][1]}", "", "规则是从几百到一千多种方案里挑出来的第一名，**实际要打折看**。做法见 `scripts/backtest_main.py`。", ""] + head
    L += [line(x["name"], x["summary"]) for x in out["strategies"]]
    if OOS:
        q = lambda z: f"{pc(z['cagr'])} | {pc(z['mdd'], 0)} | {z['sharpe']:.2f}"  # noqa: E731
        L += ["", "股票池含后来退市的股票；ST 按当时的价格推断，不用现在的名字；市净率用当时的股价和股本。", "",
              "2026-12-24 改正：以前算历史市净率用的是前复权价 × 现在的股本，以后分红多的公司会显得更便宜，等于偷看未来。独立思考排除的股票池也改成和实盘一致，压舱石改取 4 个起始周的中间值。改正前后："
              f"静水回踩 +15.3% → {pc(js['summary']['cagr'])}，独立思考 +22.0% → {pc(dl['summary']['cagr'])}，压舱石 +17.5% → {pc(an['summary']['cagr'])}，三策略组合 +18.2% → {pc(mx['summary']['cagr'])}，两策略组合 +19.1% → {pc(m2['summary']['cagr'])}。更早的数字更高，不要再用。", "",
              f"## 规则没见过的年份：{OOS['period_pre'][0][:4]}–{OOS['period_pre'][1][:4]}、{OOS['period'][0][:4]}–{OOS['period'][1][:4]}", "", "规则全部是用 2017 年以后的数据挑的，前两段没有参与过。简单做法 = 低波动、低换手、低市净率三项排名，拿 20 只，4 周调一次（`scripts/oos_simple.py`）。", "",
              "| 方案 | 2007–2010 年化 | 回撤 | 夏普 | 2011–2016 年化 | 回撤 | 夏普 | 2017 至今年化 | 回撤 | 夏普 |", "| --- |" + " --- |" * 9] + [f"| {x['name']} | {q(x['pre'])} | {q(x)} | {q(x['now'])} |" for x in OOS["rows"]]
    L += ["", "## 逐年", "", "| 年份 | " + " | ".join(x["name"] for x in out["strategies"]) + " |", "| --- |" + " --- |" * 5]
    L += [f"| {y} | " + " | ".join(pc(x["yearly"][y]) for x in out["strategies"]) + " |" for y in mx["yearly"]]
    for x in (js, dl, an):
        t = x["trade_stats"]
        L += ["", f"## {x['name']}：换一换条件", ""] + head + [line("现行规则", x["summary"])] + [line(v["name"], v) for v in x["vary"]]
        L += ["", f"逐笔 {t['交易数']:.0f} 笔：胜率 {pc(t['胜率'])[1:]}，平均每笔 {pc(t['平均收益'], 2)}，平均盈利 {pc(t['平均盈利'])}，平均亏损 {pc(t['平均亏损'])}，平均持有 {t['平均持有天数']:.0f} 个交易日。" + (f"按信号日平均每笔 {pc(t['按信号日平均'], 2)}（共 {t['信号日']} 天）；账户里实际买到约 {x['acct']['n']} 笔，平均 {pc(x['acct']['avg'], 2)}；一天出 5 只以上信号的 {x['busy']['n']} 笔平均 {pc(x['busy']['avg'], 2)}。" if x["key"] == "JS" else "")]
        if x.get("trades"):
            L += ["", "全部交易：", "", "| 股票 | 买入 | 卖出 | 收益 |", "| --- | --- | --- | --- |"] + [f"| {v['name']} | {v['buy']} | {v['sell'] or HELD} | {pc(v['ret'], 0)} |" for v in x["trades"]]
    text = "\n".join(L) + "\n"
    f.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text, f"{time.time() - t0:.0f}s，{f.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
