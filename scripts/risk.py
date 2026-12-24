"""各做法好在哪、险在哪：5 万元真实账户（只买主板、100 股取整、每笔最低 5 元佣金），三段时间接起来共 20 年。

    python scripts/risk.py run full|old|pre      # 每种做法的净值和逐笔（先跑过 capital_tiers.py prep、oos_abc.py）
    python scripts/risk.py ma full|old|pre       # A、B、C 的"大盘弱就不开新仓"换成 5~52 周均线，看是不是只有 20 周才灵
    python scripts/risk.py write                 # reports/risk.json（网页研究页用）、reports/risk_20261224.md

每种做法都取中位数：静水、A、B、C 信号多时随机挑，40 种运气；4 周调一次的换不同的起始周。
比较的基准"随便买全市场"是 start_test.py 算的：所有流动性合格的股票等权买，一个月重新平均一次，不算成本。
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import backtest_main as bm
import capital_tiers as ct
from oos_fetch import DIR
from screener import strategy

CAP, KIND = 50000, ("pre", "old", "full")
WAYS = {"A 低波回调": ({"A": 5}, 40), "C 横盘放量": ({"C": 5}, 40), "B 调整转阳": ({"B": 5}, 40), "A+简单 各一半": ({"A": 5, "SP": 5}, 40), "简单做法": ({"SP": 10}, 4), "独立思考": ({"DL": 5}, 1),
        "压舱石": ({"AN": 3}, 4), "静水回踩": ({"JS": 5}, 40), "两策略组合": ({"DL": 3, "AN": 2}, 4), "三策略组合": ({"JS": 3, "DL": 3, "AN": 2}, 40)}
CASH = .015 / 12                                                                 # 算"扣掉大盘涨跌"时的无风险利率


def hs300():
    h = pd.read_parquet(DIR / "hs300.parquet").set_index("date").close.astype(float)
    h.index = pd.to_datetime(h.index)
    return h


def run(kind):
    ct.load(kind)
    d, out = ct.G["dates"][ct.G["s0"]:], {}
    for n, (parts, k) in WAYS.items():
        cv, worst = [], []
        for i in range(k):
            ct.G["log"] = []
            cv.append(ct.one((parts, CAP, i))[0] / CAP)
            worst.append(min([x[4] for x in ct.G["log"]] or [0]))
        out[n] = (cv, worst)
    y = (d[-1] - d[0]).days / 365.25
    mid = lambda cv: (float(np.median([c[-1] ** (1 / y) - 1 for c in cv])), float(np.median([(c / np.maximum.accumulate(c) - 1).min() for c in cv])))  # noqa: E731
    ok = strategy.market_state(hs300(), 20)["ok"].reindex(ct.G["dates"]).ffill().fillna(False).values.astype(bool)
    ct.G.update({k: {t: v for t, v in ct.G[k].items() if ok[t]} for k in ("JS", "DL")})         # 主策略也加上"大盘弱就不开新仓"，看有没有用
    cut = {n: (mid(out[n][0]), mid([ct.one((WAYS[n][0], CAP, i))[0] / CAP for i in range(WAYS[n][1])])) for n in ("静水回踩", "独立思考", "三策略组合")}
    pd.to_pickle(dict(d=d, r=out, cut=cut), DIR / kind / "risk.pkl")
    for n, (cv, worst) in out.items():
        g = [c[-1] ** (1 / y) - 1 for c in cv]
        print(kind, n, f"{np.median(g):+.1%}（{np.quantile(g, .1):+.1%}~{np.quantile(g, .9):+.1%}）最惨一笔 {np.median(worst):.0%}", flush=True)
    print(kind, "加大盘过滤", {n: f"{a[0]:+.1%}/{a[1]:.0%} → {b[0]:+.1%}/{b[1]:.0%}" for n, (a, b) in cut.items()})


def ma(kind):
    """借 backtest.py 的模拟（和网页"研究"页 A、B、C 同一口径），只换大盘均线的长度，0 = 不看大盘。结果只存缓存，不动正式报告。"""
    import contextlib
    import io
    import multiprocessing as mp
    import shutil
    import tempfile
    from pathlib import Path

    import backtest as bt
    import oos_abc
    from screener import abc_rules

    main0, ctx = bt.main, mp.get_context("fork")
    weeks = (0, 5, 10, 15, 20, 25, 30, 40, 52)

    class Ready(Exception):
        pass

    def stop(*_, **__):
        raise Ready

    def main():
        with tempfile.TemporaryDirectory() as tmp:                               # main0 只用来准备数据：走到开进程池那一步就停，报告写不到仓库里
            r = Path(tmp)
            (r / "reports").mkdir()
            shutil.copy(bt.ROOT / "config.yaml", r / "config.yaml")
            bt.ROOT, bt.mp_.get_context = r, lambda *_: type("P", (), {"Pool": staticmethod(stop)})()
            with contextlib.suppress(Ready):
                main0()
            cfg = bt.yaml.safe_load((r / "config.yaml").read_text(encoding="utf-8"))
        h = hs300()
        for n in weeks[1:]:
            bt.G["X"]["market"][n] = strategy.market_state(h, n)["ok"].reindex(bt.G["dates"]).ffill().fillna(False).values.astype(bool)
        jobs = {}
        for k in "ABC":
            drop = tuple(bt.OFF[x] for x in cfg["strategies"][k].get("skip") or [])
            rule = {a: b for a, b in abc_rules.rule_of(cfg, k).items() if a != "market_ma"}
            jobs |= {(k, "均线", n): (k, drop, rule | ({"market_ma": n} if n else {}), 40, False) for n in weeks}
        with ctx.Pool(4) as pool:
            out = {t: x[0] for t, x in zip(jobs, pool.map(bt.job, list(jobs.values()), chunksize=1))}
        pd.to_pickle(out, DIR / kind / "ma_sens.pkl")
        raise Ready

    bt.main = main
    with contextlib.suppress(Ready), contextlib.redirect_stdout(io.StringIO()):
        oos_abc.main(kind)
    Z = pd.read_pickle(DIR / kind / "ma_sens.pkl")
    for k in "ABC":
        print(kind, k, "  ".join(f"{f'{n} 周' if n else '不看大盘'} {Z[(k, '均线', n)]['cagr']:+.0%}/{Z[(k, '均线', n)]['mdd']:.0%}" for n in weeks), flush=True)


def alpha(y, x, lag=3):
    """月收益对"随便买"回归：同样跟着大盘涨跌的情况下，每年多赚几个点、t 值（Newey-West）、跟大盘的程度。"""
    ok = x.notna() & y.notna()
    x, y = (x[ok] - CASH).values, (y[ok] - CASH).values
    A = np.c_[np.ones(len(x)), x]
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    e, inv = y - A @ b, np.linalg.inv(A.T @ A)
    u = A * e[:, None]
    S = u.T @ u
    for j in range(1, lag + 1):
        g = u[j:].T @ u[:-j]
        S += (1 - j / (lag + 1)) * (g + g.T)
    return b[0] * 1200, b[0] / np.sqrt((inv @ S @ inv)[0, 0]), b[1]


def months(e):
    m = e.resample("ME").last()
    r = m.pct_change()
    r.iloc[0] = m.iloc[0] - 1
    return r


def under(e):
    """两次创新高之间最长隔几个月（到今天还没回本的也算）。"""
    p, last, best = -1.0, e.index[0], 0
    for t, v in e.items():
        if v >= p:
            best, p, last = max(best, (t - last).days), v, t
    return max(best, (e.index[-1] - last).days) / 30.44


def measure(e, m):
    yr = lambda s: (s.index[-1] - s.index[0].replace(day=1)).days / 365.25  # noqa: E731
    lm = np.log1p(m)
    y, r3 = lm.groupby(m.index.year).sum(), np.expm1(lm.rolling(36).sum().dropna())
    a, b = e[:"2016"], e["2017":] / e[:"2016"].iloc[-1]
    return dict(unseen=a.iloc[-1] ** (1 / yr(a)) - 1, seen=b.iloc[-1] ** (1 / yr(b)) - 1, cagr=e.iloc[-1] ** (1 / yr(e)) - 1, mdd=(e / e.cummax() - 1).min(), under=under(e), lose3=(r3 < 0).mean(), worst3=r3.min(),
                year=np.expm1(y.min()), nobest=np.expm1((y.sum() - y.max()) / (len(y) - 1)), end=e.iloc[-1] * CAP / 1e4)


def table():
    X = {k: pd.read_pickle(DIR / k / "risk.pkl") for k in KIND}
    ew, h = pd.read_pickle(DIR / "months.pkl")["全市场平均"].dropna(), hs300()
    T, C = {}, {}
    for n, (_, runs) in WAYS.items():
        q, z, es = [], [], []
        for i in range(runs):
            s, base = [], 1.0
            for k in KIND:
                c = np.asarray(X[k]["r"][n][0][i])
                s.append(pd.Series(c * base, index=X[k]["d"]))
                base *= c[-1]
            e = pd.concat(s)
            m = months(e)
            x = ew.reindex(m.index)
            no08 = m.index[(m.index.year < 2017) & (m.index.year != 2008)]
            q.append(measure(e, m) | {"trade": min(X[k]["r"][n][1][i] for k in KIND)})
            z.append([*alpha(m[:"2016"], x[:"2016"]), *alpha(m[no08], x[no08])[:2], *alpha(m["2017":], x["2017":])[:2]])
            es.append(e)
        q, z = pd.DataFrame(q), np.median(np.array(z), axis=0)
        T[n] = q.median().to_dict() | dict(lo=q.cagr.quantile(.1), hi=q.cagr.quantile(.9), lo17=q.seen.quantile(.1), hi17=q.seen.quantile(.9), a=z[0], t=z[1], beta=z[2], a08=z[3], t08=z[4], a17=z[5], t17=z[6])
        C[n] = es[int((q.cagr - q.cagr.median()).abs().values.argmin())]
    e = (1 + ew).cumprod()
    T["随便买全市场"] = measure(e, ew)
    hs = h["2006-12-29":] / h[:"2006-12-31"].iloc[-1]
    T["沪深300"] = measure(hs.iloc[1:], months(hs)[1:])
    return pd.DataFrame(T).T, C | {"随便买全市场": e, "沪深300": hs}, h


def filt():
    Z = {k: pd.read_pickle(DIR / k / "ma_sens.pkl") for k in KIND}
    o = {}
    for nm, rng in (("5~10 周", (5, 10)), ("15~52 周", (15, 20, 25, 30, 40, 52))):
        a = [(Z[k][(r, "均线", n)]["cagr"] - Z[k][(r, "均线", 0)]["cagr"], Z[k][(r, "均线", n)]["mdd"] - Z[k][(r, "均线", 0)]["mdd"]) for k in KIND for r in "ABC" for n in rng]
        o[nm] = dict(n=len(a), up=int(sum(x[0] > 0 for x in a)), less=int(sum(x[1] > 0 for x in a)), gain=float(np.mean([x[0] for x in a])), dd=float(np.mean([x[1] for x in a])))
    return o


def write():
    T, C, h = table()
    F, ok = filt(), strategy.market_state(h, 20)["ok"]
    g = (ok != ok.shift()).cumsum()
    run_ = ok.groupby(g).agg(["first", "size"])
    weak = run_[~run_["first"].astype(bool)]["size"]
    now = dict(date=str(h.index[-1].date()), weak=not bool(ok.iloc[-1]), days=int(run_["size"].iloc[-1]), longest=int(weak.max()), since=str(h.index[0].year))
    cut = {k: pd.read_pickle(DIR / k / "risk.pkl")["cut"] for k in KIND}
    o = {"cap": CAP, "date": now["date"], "now": now, "filter": F, "cut": {n: [[round(x, 4) for x in (*cut[k][n][0], *cut[k][n][1])] for k in KIND] for n in cut["full"]}, "rows": [{"name": n, **{k: round(float(v), 6) for k, v in r.items() if pd.notna(v)}} for n, r in T.iterrows()]}
    (bm.ROOT / "reports" / "risk.json").write_text(json.dumps(o, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    pd.to_pickle(C, DIR / "risk_curves.pkl")
    p = lambda x, n=1: f"{x * 100:+.{n}f}%"  # noqa: E731
    L = ["# 什么优秀、险在哪（2026-12-24）", "",
         "5 万元真实账户（只买主板、100 股取整、每笔最低 5 元佣金），2007–2010、2011–2016、2017 至今三段接起来共 20 年，算上后来退市的股票。每种做法都取中位数。规则是用 2017 年以后的数据挑的，前十年没见过。", "",
         "| 做法 | 没见过的十年 | 2017 至今 | 20 年 | 最大回撤 | 最长多久没创新高 | 拿 3 年亏钱 / 最差 | 最差一年 | 去掉最好一年 | 最惨一笔 | 5 万变成 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in T.iterrows():
        L.append(f"| {n} | {p(r.unseen)} | {p(r.seen)} | {p(r.cagr)} | {r.mdd:.0%} | {r.under / 12:.1f} 年 | {r.lose3:.0%} / {r.worst3:.0%} | {p(r.year, 0)} | {p(r.nobest)} | {'-' if pd.isna(r.trade) else f'{r.trade:.0%}'} | {r.end:.0f} 万 |")
    L += ["", "- “拿 3 年亏钱”：20 年里每个月都当一次起点，拿满 3 年时亏钱的比例，和其中最差的结果。", "- “最惨一笔”：20 年里亏得最多的一笔交易。这些规则都没有止损。", "- 随便买全市场按月算、不扣成本；沪深300 不含分红。", "",
          "## 是真本事，还是跟着大盘涨", "", "每月收益减去“跟着大盘涨跌”的部分，剩下每年多赚几个点。括号里是 t 值，**到 2 才算不是碰巧**。", "",
          "| 做法 | 没见过的十年 | 其中去掉 2008 年 | 2017 至今（挑规则用的） | 大盘涨跌 10%，它约跟 | 运气：20 年年化的区间 |", "|---|---|---|---|---|---|"]
    for n in WAYS:
        r = T.loc[n]
        L.append(f"| {n} | {r.a:+.1f}（{r.t:.1f}） | {r.a08:+.1f}（{r.t08:.1f}） | {r.a17:+.1f}（{r.t17:.1f}） | {r.beta * 10:.1f}% | {p(r.lo)} ~ {p(r.hi)} |")
    a, b = F["15~52 周"], F["5~10 周"]
    L += ["", "- 没见过的十年里，没有一种做法的 t 值到 2。", "- “运气”：同样的规则，信号多时买到不同的股票、或从不同的周开始调仓，十次里有八次落在这个区间。", "",
          "## 大盘弱就不开新仓，换个均线长度还灵吗", "",
          f"A、B、C 三套规则 × 三段时间 × 6 种长度（15、20、25、30、40、52 周），一共 {a['n']} 次：**{a['less']} 次回撤变小**（平均少 {a['dd'] * 100:.0f} 个点），{a['up']} 次收益变高（平均每年 {a['gain'] * 100:+.1f} 个点）。换成 5~10 周就差很多：{b['n']} 次里 {b['less']} 次回撤变小，平均只少 {b['dd'] * 100:.0f} 个点。这些次数用的是同几次大跌，不是互相独立的证据。", "",
          "**但加到三个主策略上不灵**（年化 / 最大回撤，箭头后面是加上以后）：", "", "| 做法 | 2007–2010 | 2011–2016 | 2017 至今 |", "|---|---|---|---|",
          *[f"| {n} | " + " | ".join(f"{p(a[0])} / {a[1]:.0%} → {p(b[0])} / {b[1]:.0%}" for a, b in (cut[k][n] for k in KIND)) + " |" for n in cut["full"]], "",
          "2016 年以前多半变好，2017 年以后少赚一半以上。说明主策略这几年的好成绩，主要是在大盘弱的时候买、等反弹赚来的；2016 年以前这么做没有好处。所以不加，也不能指望它一直有效。", "",
          f"现在（{now['date']}）沪深300 在 20 周均线{'下方' if now['weak'] else '上方'}，已经 {now['days']} 个交易日；{now['since']} 年以来最长的一次弱势是 {now['longest']} 个交易日。弱势时 A、B、C 不开新仓。", "",
          "重跑：`python scripts/risk.py run pre|old|full`，`python scripts/risk.py ma pre|old|full`，最后 `python scripts/risk.py write`。", ""]
    (bm.ROOT / "reports" / "risk_20261224.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2]), "ma": lambda: ma(sys.argv[2]), "write": write}[sys.argv[1]]()
