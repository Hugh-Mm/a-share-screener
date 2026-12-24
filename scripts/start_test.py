"""起点偏差：回测从哪天开始、当时股票贵不贵，会不会左右结论。

    python scripts/start_test.py value      # 2005 年至今，每个月全市场的市净率、市盈率中位数（同一批股票、当时的股价和股本，含后来退市的）
    python scripts/start_test.py roll       # 每个月都当一次起点，拿 1 年、3 年、5 年；再按起点时贵不贵分组；都和同期全市场平均比
    python scripts/start_test.py write      # 写 reports/start_test.md，并把结果加进 reports/backtest_main.json 的 starts
三段（pre、old、full）都要先跑过 oos_test.py run 和 oos_simple.py。
净值 = 2007–2010、2011–2016、2017 至今三份接起来；各自独立跑，接口处重新建仓。
全市场平均 = 当月底符合流动性过滤的股票等权买入，拿一个月再重新平均，不算成本；它是"闭着眼睛随便买"的结果，用来剔除行情好坏。
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd

import backtest_main as bm
from oos_fetch import DIR, dead_codes, old_codes

OUT = DIR / "starts.json"
P = lambda x, n=1: "-" if x is None or not np.isfinite(x) else f"{x * 100:+.{n}f}%"  # noqa: E731
NAMES = ["三策略组合", "两策略组合", "简单做法", "简单做法加低市盈率", "静水回踩", "独立思考", "压舱石", "A 低波回调", "B 调整转阳", "C 横盘放量"]


def avail(p):
    return pd.Timestamp(p.year, 4, 30) if p.month == 3 else pd.Timestamp(p.year, 8, 31) if p.month == 6 else pd.Timestamp(p.year, 10, 31) if p.month == 9 else pd.Timestamp(p.year + 1, 4, 30)


ME = pd.date_range("2005-06-30", "2026-12-31", freq="ME")
KINDS = {"pre": (2007, 2010), "old": (2011, 2016), "full": (2017, 2026)}


def _one(c):
    """一只股票每个月底的市净率、市盈率倒数、总市值（当时的股价 × 当时财报里的股本）。停牌超过一个月的算没有。"""
    a, b = DIR / "real" / f"{c}.parquet", DIR / "fin" / f"{c}.parquet"
    if not a.exists() or not b.exists():
        return None
    r = pd.read_parquet(a, columns=["date", "px", "amt"])
    r = [r[(r.px > 0) & (r.amt.abs() > 0)][["date", "px"]]]
    for k in ("pre_raw", "pre_dead"):                                 # 2010 年 3 月以前的股价
        g = DIR / k / f"{c}.parquet"
        if g.exists():
            t = pd.read_parquet(g, columns=["date", "close", "volume"])
            t = t[(t.close > 0) & (t.volume > 0)]
            r.insert(0, pd.DataFrame({"date": pd.to_datetime(t.date).dt.strftime("%Y-%m-%d"), "px": t.close.values}))
    r = pd.concat(r, ignore_index=True).drop_duplicates("date", keep="last")
    f = pd.read_parquet(b).sort_values("period")
    f = f[f.period >= "2003-12-31"]
    if len(r) < 60 or len(f) < 5:
        return None
    m = r.sort_values("date").groupby(r["date"].str[:7]).px.last()
    s = m.reindex(ME.strftime("%Y-%m")).values
    ttm = f.np_q.rolling(4).sum().values
    av = np.array([avail(p) for p in f.period], dtype="datetime64[ns]")
    i = np.searchsorted(av, ME.values.astype("datetime64[ns]"), side="right") - 1
    g = lambda x: np.where(i >= 0, np.asarray(x, float)[np.maximum(i, 0)], np.nan)  # noqa: E731
    mv, eq = s * g(f["cap"].ffill()), g(f["equity"].ffill())
    return np.where(eq > 0, mv / eq, np.nan), g(ttm) / mv, mv


def value():
    me = ME
    with mp.get_context("fork").Pool(4) as pool:
        R = [x for x in pool.map(_one, old_codes() + dead_codes(), chunksize=40) if x is not None]
    pb, ep, mv = (pd.DataFrame(np.array([x[k] for x in R]).T, index=me) for k in (0, 1, 2))
    ok = pb.notna() & ep.notna() & (pb < 100)
    z = pd.DataFrame({"n": ok.sum(axis=1), "pb": pb.where(ok).median(axis=1), "pe": 1 / ep.where(ok).median(axis=1),
                      "pb_big": pb.where(ok & mv.rank(axis=1, ascending=False).le(300)).median(axis=1)})
    z = z[z.n > 500]
    z["pct"] = z.pb.rank(pct=True)
    z.to_pickle(DIR / "value.pkl")
    for d in ("2005-11-30", "2006-12-31", "2007-09-30", "2008-10-31", "2010-12-31", "2012-11-30", "2013-06-30", "2014-06-30", "2015-05-31", "2016-01-31", "2016-12-31", "2018-12-31", "2020-12-31", "2021-12-31", "2022-10-31", "2024-01-31", "2024-08-31", "2025-12-31", "2026-06-30", str(z.index[-1].date())):
        q = z.loc[:d].iloc[-1]
        print(z.loc[:d].index[-1].date(), f"{int(q.n)} 只 市净率中位 {q.pb:.2f} 市盈率中位 {q.pe:.0f} 最大 300 只市净率 {q.pb_big:.2f}  历史分位 {q.pct:.0%}")


def curves():
    """每种做法接起来的月收益，和同期全市场平均、沪深300。"""
    M = {}
    for k in KINDS:
        x = pd.read_pickle(DIR / k / "curves.pkl")
        d = x["d"]
        s = pd.read_pickle(DIR / k / "simple.pkl")
        med = lambda L: np.median(np.array(L), axis=0)  # noqa: E731
        cv = {"三策略组合": med(bm.combo(d, x["js"], x["dl"], x["an"])), "两策略组合": med(bm.combo(d, None, x["dl"], x["an"])), "简单做法": s["cv"][("三因子（低波动+低换手+低 PB）", 20)],
              "静水回踩": med(x["js"]), "独立思考": np.asarray(x["dl"]), "压舱石": med(x["an"])}
        cv["简单做法加低市盈率"] = np.mean([np.cumprod(1 + r) for r in pd.read_pickle(DIR / k / "opt.pkl")["S1"]], axis=0)          # optimize.py
        f = bm.ROOT / "reports" / "backtest.json" if k == "full" else DIR / k / "rep" / "reports" / "backtest.json"                # oos_abc.py
        j = json.loads(f.read_text(encoding="utf-8"))
        assert j["equity_dates"] == [x.strftime("%Y-%m-%d") for x in d], f"{f} 和其他曲线的日期对不上，先重跑 oos_abc.py {k}"
        cv |= {x["name"]: np.asarray(x["equity"], float) for x in j["strategies"] if x["key"] != "O"}
        K = pd.read_pickle(DIR / k / "best.pkl")
        D, st = K["D"], pd.read_pickle(DIR / k / "st.pkl")
        s0, C, U = D["start_i"], D["C"], K["univ"] & ~st
        dd = D["dates"][s0 - 1:]
        last = [i for i in range(s0 - 1, len(D["dates"])) if i + 1 == len(D["dates"]) or D["dates"][i + 1].month != D["dates"][i].month]
        ew = [np.nanmean(np.where(U[a], C[b] / C[a] - 1, np.nan)) for a, b in zip(last, last[1:])]
        m = pd.DataFrame({n: pd.Series(c, index=d).resample("ME").last().pipe(lambda e: e / e.shift(1).fillna(1.0) - 1) for n, c in cv.items()})
        m["全市场平均"] = pd.Series(ew, index=m.index[:len(ew)])
        M[k] = m
        del K, D, dd
    m = pd.concat([M[k] for k in KINDS])
    h = pd.read_parquet(DIR / "hs300.parquet").set_index("date").close.resample("ME").last().pct_change()
    m["沪深300"] = h.reindex(m.index)
    return m


def roll():
    m, v = curves(), pd.read_pickle(DIR / "value.pkl")
    m.to_pickle(DIR / "months.pkl")
    L = np.log1p(m)
    out = {"months": [str(m.index[0].date()), str(m.index[-1].date())], "roll": {}, "value": {}, "now": {}}
    yrs = lambda n, y: L[n].rolling(12 * y).sum().shift(-12 * y).dropna() / y  # noqa: E731    从下个月起拿 y 年的年化（对数）
    pre = pd.Timestamp("2006-12-31")
    L.loc[pre] = 0.0                                                # 2007 年 1 月初也算一个起点
    L.sort_index(inplace=True)
    for y in (1, 3, 5):
        rows = {}
        for n in NAMES + ["全市场平均", "沪深300"]:
            r = np.expm1(yrs(n, y))
            a, h = np.expm1(yrs("全市场平均", y)).reindex(r.index), np.expm1(yrs("沪深300", y)).reindex(r.index)
            rows[n] = {"n": len(r), "mid": r.median(), "worst": r.min(), "best": r.max(), "lose": (r < 0).mean(), "vs_all": (r > a).mean(), "ex_all": (r - a).median(), "vs_300": (r > h).mean()}
        out["roll"][str(y)] = rows
        print(f"\n拿 {y} 年，{rows['简单做法']['n']} 个起点")
        for n, q in rows.items():
            print(f"  {n}：中位年化 {P(q['mid'])} 最差 {P(q['worst'])} 最好 {P(q['best'])} 亏钱 {q['lose']:.0%} | 赢全市场平均 {q['vs_all']:.0%}（中位多 {P(q['ex_all'])}）赢沪深300 {q['vs_300']:.0%}")
    # 按起点时贵不贵分组（市净率中位数在 2006 年底以来的三等分），拿 1 年
    q = v.pb.reindex(L.index)
    lab = pd.cut(q.rank(pct=True), [0, 1 / 3, 2 / 3, 1], labels=["便宜", "中间", "贵"])
    print("\n三等分的市净率分界：", q.quantile([1 / 3, 2 / 3]).round(2).tolist(), "现在", round(float(v.pb.iloc[-1]), 2), f"分位 {v.pct.iloc[-1]:.0%}")
    out["cuts"], out["now"] = q.quantile([1 / 3, 2 / 3]).round(2).tolist(), {"date": str(v.index[-1].date()), "pb": round(float(v.pb.iloc[-1]), 2), "pe": round(float(v.pe.iloc[-1]), 1), "pct": round(float(v.pct.iloc[-1]), 2)}
    out["then"] = {d: {"pb": round(float(v.pb.loc[:d].iloc[-1]), 2), "pe": round(float(v.pe.loc[:d].iloc[-1]), 1), "pct": round(float(v.pct.loc[:d].iloc[-1]), 2)} for d in ("2006-12-31", "2010-12-31", "2016-12-31")}
    for seg, (a, b) in {"全部": ("2006-12-31", "2027"), "2007–2010": ("2006-12-31", "2010-11-30"), "2011–2016": ("2010-12-31", "2016-11-30"), "2017 至今": ("2016-12-31", "2027")}.items():
        print(seg, "起点里 便宜/中间/贵 各几个月", lab.loc[a:b].value_counts().to_dict())
        out["value"][seg] = {}
        for n in NAMES + ["全市场平均", "沪深300"]:
            r = np.expm1(yrs(n, 1)).loc[a:b]
            e = r - np.expm1(yrs("全市场平均", 1)).reindex(r.index)
            g = {k: {"mid": float(r[lab.reindex(r.index) == k].median()), "ex": float(e[lab.reindex(r.index) == k].median()), "n": int((lab.reindex(r.index) == k).sum())} for k in ("便宜", "中间", "贵")}
            out["value"][seg][n] = g
            print(f"  {n}：" + "；".join(f"{k} {P(z['mid'])}（比全市场 {P(z['ex'])}）" for k, z in g.items() if z["n"]))
    # 每个自然年比全市场平均多多少
    Y = np.expm1(L.groupby(L.index.year).sum()).iloc[1:]
    X = Y.sub(Y["全市场平均"], axis=0)
    print((Y * 100).round(0).to_string())
    for a, b in KINDS.values():
        z = np.expm1(L.loc[str(a):str(b)].mean() * 12)
        print(a, b, "年化", (z * 100).round(1).to_dict(), "\n   比全市场", ((z - z["全市场平均"]) * 100).round(1).to_dict(), "\n   赢全市场的年份", {n: int((X.loc[a:b, n] > 0).sum()) for n in NAMES}, "/", b - a + 1)
        out.setdefault("ann", {})[f"{a}-{b}"] = {k: float(x) for k, x in z.items()}
    OUT.write_text(json.dumps(out, ensure_ascii=False, default=float))


def write():
    o = json.loads(OUT.read_text())
    A, V, N = o["ann"], o["value"]["全部"], o["now"]
    al, U = NAMES + ["全市场平均", "沪深300"], "全市场平均"
    ex = lambda n, k: A[k][n] - A[k][U]  # noqa: E731
    K = [f"{a}-{b}" for a, b in KINDS.values()]
    rows = [{"name": n, "ex_pre": ex(n, K[0]), "ex_old": ex(n, K[1]), "ex_now": ex(n, K[2]), "cheap": V[n]["便宜"]["mid"], "dear": V[n]["贵"]["mid"]} for n in al]
    f = bm.ROOT / "reports" / "backtest_main.json"
    j = json.loads(f.read_text(encoding="utf-8"))
    N["date"] = min(N["date"], j["period"][1])                       # 估值按月底记，最后一个月写实际的数据日
    j["starts"] = {"rows": rows, "now": N, "then": o["then"], "cuts": o["cuts"], "all": [A[k][U] for k in K], "n": o["roll"]["1"]["简单做法"]["n"]}
    f.write_text(json.dumps(j, ensure_ascii=False, default=float, separators=(",", ":")), encoding="utf-8")
    pt = lambda x: f"{x * 100:+.1f}"  # noqa: E731
    T = o["then"]
    L = ["# 起点会不会左右回测结论", "", "用户 2026-12-23 问：以前的数据是不是从股票便宜时开始算，现在是从贵的时候开始算？怎么改进测试方法？2026-12-24 补上 2007–2010 年，并改正了历史市净率偷看以后分红的错，全部重算。", "",
         "## 一、三段的起点贵不贵", "", "同一批股票（含后来退市的），用当时的股价、当时财报里的股本和净资产算，取中位数：", "", "| 时间 | 市净率 | 市盈率 | 在 2005 年以来的位置 |", "| --- | --- | --- | --- |"]
    for lab, z in (("2006 年底（2007–2010 的起点）", T["2006-12-31"]), ("2010 年底（2011–2016 的起点）", T["2010-12-31"]), ("2016 年底（2017 至今的起点）", T["2016-12-31"]), (f"现在（{N['date']}）", N)):
        L.append(f"| {lab} | {z['pb']:.2f} | {z['pe']:.0f} | 比 {z['pct']:.0%} 的月份贵 |")
    L += ["", "- 2005 年底和 2008 年 10 月的低点都是 1.62，2007 年 9 月和 2015 年 5 月的高点是 6.13 和 6.25。现在按市净率算便宜；市盈率仍高，因为很多公司利润差。",
          f"- 随便买全市场，三段平均每年 {P(A[K[0]][U])}、{P(A[K[1]][U])}、{P(A[K[2]][U])}，行情本身差很多，所以只看赚多少没法比，要看比随便买多多少。", "",
          "## 二、剔除行情：每年比“随便买”多几个点", "", "随便买 = 每个月底把符合流动性过滤的股票等权全买，拿一个月再平均一次，不算成本。", "", "| 做法 | 2007–2010（没见过） | 2011–2016（没见过） | 2017 至今（用来挑规则） |", "| --- | --- | --- | --- |"]
    L += [f"| {x['name']} | {pt(x['ex_pre'])} | {pt(x['ex_old'])} | {pt(x['ex_now'])} |" for x in rows if x["name"] != U]
    L += ["", "- **三个主策略和两个组合，在两段没见过的年份里每年都比随便买少 7~13 个点**，两段几乎一样，不是碰巧。2017 至今那一列的优势，主要是用同一段数据挑规则挑出来的。",
          "- 简单做法两段都和随便买差不多，没有掉队。",
          "- A、B、C 也没有掉队；A 在 2007–2010 多出来的部分，几乎全靠 2008 年“大盘弱势不开仓”躲过大跌（2008 年 A +1%，随便买 −65%），其余三年都跑输。",
          "- 静水、A、B、C 信号多时是随机挑、取中位数；只买主板、扣最低佣金的小账户见 `risk_20261224.md`、`capital_tiers.json`。", "", "## 三、每个月都当一次起点", ""]
    for y in ("1", "3", "5"):
        R = o["roll"][y]
        L += [f"拿 {y} 年，{R['简单做法']['n']} 个起点（2007–2026）：", "", "| 做法 | 年化中位 | 最差 | 最好 | 亏钱的起点 | 赢过随便买 |", "| --- | --- | --- | --- | --- | --- |"]
        L += [f"| {n} | {P(q['mid'])} | {P(q['worst'])} | {P(q['best'])} | {q['lose']:.0%} | {'-' if n == U else format(q['vs_all'], '.0%')} |" for n, q in R.items()] + [""]
    L += ["## 四、起点便宜和贵，差多少（拿 1 年的中位数，括号里是比随便买多几个点）", "", f"按市净率中位数三等分：低于 {o['cuts'][0]} 算便宜，高于 {o['cuts'][1]} 算贵。", ""]
    for seg, S in o["value"].items():
        L += [f"**{seg}**（便宜 {S['简单做法']['便宜']['n']} 个起点，中间 {S['简单做法']['中间']['n']} 个，贵 {S['简单做法']['贵']['n']} 个）", "", "| 做法 | 便宜 | 中间 | 贵 |", "| --- | --- | --- | --- |"]
        L += [f"| {n} | " + " | ".join(f"{P(S[n][k]['mid'])}" + ("" if n == U else f"（{pt(S[n][k]['ex'])}）") for k in ("便宜", "中间", "贵")) + " |" for n in al] + [""]
    L += ["- 从便宜时开始，几乎什么都赚得更多，“随便买”也一样；从贵时开始，随便买亏钱，这些做法大多少亏。它们主要是**防守型**。", "",
          "## 五、以后的测试按这个来", "", "1. 不只看一个起点：每个月都当一次起点，看中位数、最差、亏钱的比例。", "2. 不只看赚多少：同时看比“随便买”多多少，把行情好坏剔掉。", "3. 按起点时贵不贵分开看。", "4. 见过的年份和没见过的年份永远分开列，不合成一个数。", "",
          "## 局限", "", "- 相邻起点的持有期大量重叠，20 年里真正的贵贱轮回只有四五次，几百个起点远没有看上去那么多。", "- 便宜的起点大多落在 2017 年以后，正是用来挑规则的年份，所以精调过的几种在“便宜”一栏偏高。", "- 三等分用了全部年份的数据，只用来描述，不能当买卖信号。",
          "- 2017 年以后新上市的公司不在估值统计里。三段净值接起来，接口处重新建仓。", "- 成本都按现在的费率算；2007–2008 年印花税最高到 0.3% 双边，当时真做会更贵。分红税没算，简单做法每年约少 0.2 个点。", "",
          "重跑：`python scripts/start_test.py value && python scripts/start_test.py roll && python scripts/start_test.py write`（先跑过 oos_test.py、oos_simple.py、oos_abc.py、optimize.py run；`oos_test.py publish` 会重写 backtest_main.json，之后要再跑一次 write）。", ""]
    (bm.ROOT / "reports" / "start_test.md").write_text("\n".join(L), encoding="utf-8")
    print("已写 reports/start_test.md")
    for x in rows:
        print(x["name"], pt(x["ex_pre"]), pt(x["ex_old"]), pt(x["ex_now"]))


if __name__ == "__main__":
    {"value": value, "roll": roll, "write": write}[sys.argv[1]]()
