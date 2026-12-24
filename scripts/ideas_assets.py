"""甲（资产分散）、乙的美国检验、庚（日历）、壬（几种做法怎么搭）。方案见 reports/ideas_20261224.md。

    python scripts/ideas_assets.py fetch        # 黄金、标普500、国债、汇率的日线（腾讯、新浪外汇），美国 1871 年以来的月度数据（GitHub datasets/s-and-p-500）
    python scripts/ideas_assets.py assets       # 甲
    python scripts/ideas_assets.py us           # 乙：贵的时候才该躲均线？用美国 1891 年以来检验
    python scripts/ideas_assets.py calendar     # 庚
    python scripts/ideas_assets.py blend        # 壬
    python scripts/ideas_assets.py judge        # 甲、壬是不是碰巧
    python scripts/ideas_assets.py final        # 站得住的几块拼起来（先跑 ideas.py half full|old|pre）；save 写 reports/ideas.json
"""
from __future__ import annotations

import re
import sys
import time

import numpy as np
import pandas as pd

import risk
from oos_fetch import DIR

NEW = DIR.parent / "new"
SEG = {"2007–2010": ("2007", "2010"), "2011–2016": ("2011", "2016"), "2017 至今": ("2017", "2026")}
CASH = .015 / 12


def fetch():
    import requests
    NEW.mkdir(exist_ok=True)
    ua = {"User-Agent": "Mozilla/5.0", "Referer": "https://gu.qq.com/"}

    def bars(sym, y0, api, adj):
        out = []
        for y in range(y0, 2027, 2):
            for k in range(4):
                try:
                    j = requests.get(f"https://web.ifzq.gtimg.cn/appstock/app/{api}/get?param={sym},day,{y}-01-01,{y + 1}-12-31,640,{adj}", headers=ua, timeout=15).json()["data"][sym]
                    break
                except Exception:
                    time.sleep(1 + k)
            else:
                raise SystemExit(f"{sym} {y} 没取到")
            out += next((j[q] for q in (adj + "day", "day") if q in j), [])
        x = pd.DataFrame([r[:6] for r in out], columns=["date", "open", "close", "high", "low", "vol"]).drop_duplicates("date")
        return x.assign(date=pd.to_datetime(x.date)).set_index("date").astype(float).sort_index()
    for sym, y0, api, adj in (("sh518880", 2013, "fqkline", "hfq"), ("sh513500", 2013, "fqkline", "hfq"), ("sh511010", 2013, "fqkline", "hfq"), ("sh000012", 2005, "fqkline", "hfq"),
                              ("sh513100", 2013, "fqkline", "hfq"), ("usGLD.AM", 2005, "usfqkline", "qfq"), ("usSPY.AM", 2005, "usfqkline", "qfq")):
        bars(sym, y0, api, adj).to_parquet(NEW / f"{sym}.parquet")
    t = requests.get("https://vip.stock.finance.sina.com.cn/forex/api/jsonp.php/var%20_fx=/NewForexService.getDayKLine?symbol=fx_susdcny", headers={**ua, "Referer": "https://finance.sina.com.cn"}, timeout=30).text
    r = [x.split(",") for x in re.search(r'"(.*)"', t).group(1).split("|") if x]
    pd.DataFrame({"close": [float(x[4]) for x in r]}, index=pd.to_datetime([x[0] for x in r])).to_parquet(NEW / "usdcny.parquet")
    (NEW / "us150.csv").write_text(requests.get("https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv", timeout=30).text)


def series():
    """每月收益（人民币）：上市以后用 A 股账户真能买到的 ETF，上市以前用美股 ETF × 汇率（每年扣 0.6% 费用）、国债指数。"""
    rd = lambda s: pd.read_parquet(NEW / f"{s}.parquet").close.pipe(lambda x: x.set_axis(pd.DatetimeIndex(x.index).as_unit("ns")))  # noqa: E731
    me = lambda x: x.resample("ME").last().pct_change()  # noqa: E731
    fx = rd("usdcny")

    def splice(etf, us, fee=.006):
        a, b = rd(etf), rd(us)
        m = me(b * fx.reindex(b.index).ffill()) - fee / 12
        z = me(a).iloc[2:]                                                       # 上市头两个月不用
        return pd.concat([m[:z.index[0] - pd.Timedelta(days=1)], z])
    g, s = splice("sh518880", "usGLD.AM"), splice("sh513500", "usSPY.AM")
    b = me(rd("sh000012"))
    z = me(rd("sh511010")).iloc[2:]
    b = pd.concat([b[:z.index[0] - pd.Timedelta(days=1)], z])
    return pd.DataFrame({"黄金": g, "标普500": s, "国债": b})["2007":"2026"]


def paths(n):
    """一种做法 20 年连起来的月收益，每种运气一列。"""
    X = {k: pd.read_pickle(DIR / k / "risk.pkl") for k in risk.KIND}
    out = []
    for i in range(risk.WAYS[n][1]):
        s, base = [], 1.0
        for k in risk.KIND:
            c = np.asarray(X[k]["r"][n][0][i])
            s.append(pd.Series(c * base, index=X[k]["d"]))
            base *= c[-1]
        out.append(risk.months(pd.concat(s)))
    return pd.concat(out, axis=1)


def yearly(R, w, cost=.001):
    """按比例 w 拿几样东西，每年底恢复一次比例；换手部分扣 0.1%。R、w 都是 DataFrame / dict，w 可以每月变（趋势版）。"""
    v, out, tgt = None, [], None
    for t, r in R.iterrows():
        if v is None or t.month == 1:
            tgt = pd.Series(w)
            s = 1.0 if v is None else v.sum()
            c = 0 if v is None else (v - tgt * s).abs().sum() * cost
            v = tgt * (s - c)
        a = v.sum()
        v = v * (1 + r[v.index])
        out.append(v.sum() / a - 1)
    return pd.Series(out, index=R.index)


def stat(m):
    lm = np.log1p(m)
    e = np.exp(lm.cumsum())
    e = pd.concat([pd.Series([1.0], index=[m.index[0] - pd.offsets.MonthEnd(1)]), e])
    r3 = np.expm1(lm.rolling(36).sum().dropna())
    x = m - CASH
    return dict(cagr=np.expm1(lm.mean() * 12), mdd=(e / e.cummax() - 1).min(), sharpe=x.mean() / x.std() * 12 ** .5, under=risk.under(e) / 12, lose3=(r3 < 0).mean() if len(r3) else np.nan, vol=m.std() * 12 ** .5)


def line(n, F):
    """F：每种运气一列的月收益。"""
    o = []
    for a, b in (*SEG.values(), ("2007", "2026")):
        q = pd.DataFrame([stat(F[c][a:b].dropna()) for c in F]).median()
        o.append(f"{q.cagr:+.1%}/{q.mdd:.0%}/夏普{q.sharpe:.2f}" + (f"/最久{q.under:.1f}年/拿3年亏{q.lose3:.0%}" if a == "2007" and b == "2026" else ""))
    print(f"{n:<16}", "  ".join(o), flush=True)
    return o


def assets():
    A = series()
    print("月相关\n", pd.concat([A, paths("A+简单 各一半").mean(axis=1).rename("A+简单")], axis=1).corr().round(2).to_string())
    for n in A:
        line(n, A[[n]])
    P = paths("A+简单 各一半")
    trend = (np.exp(np.log1p(A).cumsum()) > np.exp(np.log1p(A).cumsum()).rolling(10, min_periods=8).mean()).shift(1).fillna(True)

    def mix(w, tr=False, flat=False):
        B = A.copy()
        if flat:                                                                 # 假设黄金、美股以后平均只赚国债那么多，只留下涨跌的形状
            for q in ("黄金", "标普500"):
                B[q] = B[q] - B[q].mean() + B["国债"].mean()
        if tr:
            for q in ("黄金", "标普500"):
                B[q] = B[q].where(trend[q], B["国债"])
        out = {}
        for c in P:
            s = P[c]
            if tr:
                e = np.exp(np.log1p(s).cumsum())
                s = s.where((e > e.rolling(10, min_periods=8).mean()).shift(1).fillna(True), B["国债"])
            out[c] = yearly(pd.concat([s.rename("股"), B], axis=1).dropna(), w)
        return pd.DataFrame(out)
    print("\n做法 | 2007–2010 | 2011–2016 | 2017 至今 | 20 年")
    line("A+简单（对照）", P)
    line("A+简单和国债各半", mix({"股": .5, "国债": .5}))
    q = {"股": .25, "黄金": .25, "标普500": .25, "国债": .25}
    h = {"股": .5, "黄金": 1 / 6, "标普500": 1 / 6, "国债": 1 / 6}
    out = {}
    for n, w, tr in (("甲1 四等分", q, False), ("甲2 一半股票", h, False), ("甲3 四等分+趋势", q, True)):
        out[n] = mix(w, tr)
        line(n, out[n])
        line("  假设只赚国债的钱", mix(w, tr, flat=True))
    pd.to_pickle(dict(P=P, A=A, out=out), DIR / "ideas_assets.pkl")


def us():
    x = pd.read_csv(NEW / "us150.csv", parse_dates=["Date"]).set_index("Date")
    x = x.apply(pd.to_numeric, errors="coerce")
    p, pe = x.SP500, x.PE10.where(x.PE10 > 0)
    dv = x.Dividend.ffill() / 12 / p
    r = (p.shift(-1) / p - 1 + dv) - x["Long Interest Rate"] / 1200                # 下个月股票比国债多赚多少
    below = p < p.rolling(10).mean()
    rich = pe > pe.expanding(120).median()
    ok = pe.expanding(120).median().notna() & r.notna()
    t2 = lambda a, b: (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b)) if min(len(a), len(b)) > 5 else np.nan  # noqa: E731
    for lab, (a, b) in {"1891–2026": ("1891", "2026"), "1891–1945": ("1891", "1945"), "1946–1989": ("1946", "1989"), "1990–2026": ("1990", "2026")}.items():
        z = pd.DataFrame({"r": r, "below": below, "rich": rich})[ok][a:b]
        g = lambda b_, r_: z.r[(z.below == b_) & (z.rich == r_)]  # noqa: E731
        print(lab, "  ".join(f"{'贵' if rr else '便宜'}·均线{'下' if bb else '上'} 每月{g(bb, rr).mean():+.2%}（{len(g(bb, rr))}月）" for rr in (True, False) for bb in (True, False)),
              f" | 贵的时候跌破均线比没跌破差 {(g(True, True).mean() - g(False, True).mean()) * 1200:+.1f} 点/年（t {t2(g(True, True), g(False, True)):+.1f}），便宜时 {(g(True, False).mean() - g(False, False).mean()) * 1200:+.1f} 点/年（t {t2(g(True, False), g(False, False)):+.1f}）")
    # 三种用法比一比：一直拿；跌破均线就换国债；只有贵的时候跌破才换国债
    q = pd.DataFrame({"一直拿": r, "跌破均线就躲": r.where(~below, 0), "贵的时候跌破才躲": r.where(~(below & rich), 0), "便宜的时候跌破才躲": r.where(~(below & ~rich), 0)})[ok]
    for lab, (a, b) in {"1891–2026": ("1891", "2026"), "1891–1945": ("1891", "1945"), "1946–1989": ("1946", "1989"), "1990–2026": ("1990", "2026")}.items():
        print(lab, "  ".join(f"{n} 比国债多{np.expm1(np.log1p(q[n][a:b]).mean() * 12):+.1%}/回撤{(lambda e: (e / e.cummax() - 1).min())(np.exp(np.log1p(q[n][a:b]).cumsum())):.0%}/夏普{q[n][a:b].mean() / q[n][a:b].std() * 12 ** .5:.2f}" for n in q))


def calendar():
    for k, (a, b) in zip(risk.KIND, SEG.values()):
        Z = pd.read_pickle(DIR / k / "short_cache.pkl")
        r = pd.Series(np.nan_to_num(Z["mk"]), index=Z["dates"])[a:b]
        d = r.index
        m = d.to_period("M")
        pos, left = pd.Series(1, index=d).groupby(m).cumsum(), pd.Series(1, index=d)[::-1].groupby(m[::-1]).cumsum()[::-1]
        turn = (pos <= 5) | (left <= 3)
        t = lambda x, y: (x.mean() - y.mean()) / np.sqrt(x.var() / len(x) + y.var() / len(y))  # noqa: E731
        gap = pd.Series(d, index=d).diff().dt.days
        cny = [i for i in range(1, len(d)) if gap.iloc[i] >= 7 and d[i].month in (1, 2, 3)]
        w = pd.Series(False, index=d)
        for i in cny:
            w.iloc[max(0, i - 10):i + 10] = True
        print(f"{a}–{b} 月底月初 每天 {r[turn].mean():+.3%}（占 {turn.mean():.0%} 的天数） 其他日子 {r[~turn].mean():+.3%}  t {t(r[turn], r[~turn]):+.1f}   |   春节前后（{len(cny)} 次） 每天 {r[w].mean():+.3%}  其他日子 {r[~w].mean():+.3%}  t {t(r[w], r[~w]):+.1f}")


def blend():
    N = ["A 低波回调", "B 调整转阳", "C 横盘放量", "简单做法", "独立思考", "压舱石", "静水回踩"]
    P = {n: paths(n) for n in N}
    rng = np.random.default_rng(0)
    A, B = {}, {}
    for i in range(40):                                                          # 每种做法随机抽一条运气
        R = pd.concat([P[n].iloc[:, rng.integers(P[n].shape[1])].rename(n) for n in N], axis=1).dropna()
        A[i] = yearly(R, {n: 1 / len(N) for n in N})
        past = np.log1p(R).rolling(12).sum().shift(1)
        best = past.fillna(-9).idxmax(axis=1).where(past.notna().all(axis=1))
        s = pd.Series([R.loc[t, best[t]] if isinstance(best[t], str) else R.loc[t].mean() for t in R.index], index=R.index)
        B[i] = s - .003 * (best != best.shift(1)).astype(float)                    # 换做法要换股票，一次按 0.3% 算
    print("做法 | 2007–2010 | 2011–2016 | 2017 至今 | 20 年")
    for n in ("A 低波回调", "简单做法", "A+简单 各一半", "三策略组合"):
        line(n, paths(n))
    line("壬1 七种平分", pd.DataFrame(A))
    line("壬2 追近一年最好的", pd.DataFrame(B))
    pd.to_pickle(dict(A=pd.DataFrame(A), B=pd.DataFrame(B)), DIR / "ideas_blend.pkl")


def daily(days):
    """黄金、标普500、国债每天的价格（人民币），对齐到 A 股交易日。拼接办法和 series() 一样。"""
    rd = lambda s: pd.read_parquet(NEW / f"{s}.parquet").close.pipe(lambda x: x.set_axis(pd.DatetimeIndex(x.index).as_unit("ns")))  # noqa: E731
    on = lambda x: x.reindex(x.index.union(days)).ffill().reindex(days)  # noqa: E731
    fx, out = on(rd("usdcny")), {}
    for n, etf, old, us_ in (("黄金", "sh518880", "usGLD.AM", 1), ("标普500", "sh513500", "usSPY.AM", 1), ("国债", "sh511010", "sh000012", 0)):
        a, b = on(rd(etf)).pct_change(), (on(rd(old)) * (fx if us_ else 1)).pct_change() - (.006 / 244 if us_ else 0)
        z = rd(etf).index[0] + pd.Timedelta(days=60)
        out[n] = a.where(days >= z, b)
    return pd.DataFrame(out).fillna(0.0)


def final():
    """站得住的几块拼起来，5 万元真实账户，每天的净值。每年第一个交易日恢复一次比例，换手部分扣 0.1%。"""
    H = {k: pd.read_pickle(DIR / k / "ideas_half.pkl") for k in risk.KIND}

    def chain(v, i):
        s, base = [], 1.0
        for k in risk.KIND:
            c = H[k][v][i] * base
            s.append(c)
            base = c.iloc[-1]
        return pd.concat(s)
    e0 = chain("A+简单 5 万", 0)
    A = daily(e0.index)
    F = A.copy()                                                                 # 假设黄金、美股平均只赚国债那么多，只留下涨跌的形状
    for q in ("黄金", "标普500"):
        F[q] = F[q] - F[q].mean() + F["国债"].mean()

    def mix(e, w, flat=False):
        r = pd.concat([e.pct_change().fillna(e.iloc[0] - 1).rename("股"), F if flat else A], axis=1)[list(w)].values
        yr, tgt, v, out = e.index.year, np.array(list(w.values())), np.array(list(w.values())), []
        for t in range(len(r)):
            if t and yr[t] != yr[t - 1]:
                s = v.sum()
                v = tgt * (s - np.abs(v - tgt * s).sum() * .001)
            v = v * (1 + r[t])
            out.append(v.sum())
        return pd.Series(out, index=e.index)
    T, B = {"股": .5, "黄金": 1 / 6, "标普500": 1 / 6, "国债": 1 / 6}, {"股": .5, "国债": .5}
    W = {"A+简单，全放股票": ("A+简单 5 万", None), "A+简单（防火门），全放股票": ("A+简单（防火门） 5 万", None), "一半 A+简单，一半国债": ("A+简单 2.5 万", B), "一半 A+简单（防火门），一半国债": ("A+简单（防火门） 2.5 万", B),
         "一半 A+简单，一半黄金、标普、国债": ("A+简单 2.5 万", T), "一半 A+简单（防火门），一半黄金、标普、国债": ("A+简单（防火门） 2.5 万", T),
         "  同上，黄金和标普只赚国债的钱": ("A+简单（防火门） 2.5 万", T), "一半三策略，一半黄金、标普、国债": ("三策略 2.5 万", T), "一半三策略，一半国债": ("三策略 2.5 万", B)}
    X = {k: pd.read_pickle(DIR / k / "risk.pkl") for k in risk.KIND}
    E = {n: [chain(v, i) if w is None else mix(chain(v, i), w, flat=n.startswith("  ")) for i in range(24)] for n, (v, w) in W.items()}
    E["三策略组合（今天页在跟的）"] = []
    for i in range(24):
        s, base = [], 1.0
        for k in risk.KIND:
            c = np.asarray(X[k]["r"]["三策略组合"][0][i])
            s.append(pd.Series(c * base, index=X[k]["d"]))
            base *= c[-1]
        E["三策略组合（今天页在跟的）"].append(pd.concat(s))
    rows = []
    for n, es in E.items():
        q = []
        for e in es:
            m = risk.months(e)
            x = risk.measure(e, m)
            for lab, (a, b) in SEG.items():
                p = e[:str(int(a) - 1)]
                z = e[a:b] / (p.iloc[-1] if len(p) else 1.0)
                x[f"c{a}"] = z.iloc[-1] ** (365.25 / ((z.index[-1] - z.index[0].replace(day=1)).days + 1)) - 1
                x[f"d{a}"] = min((z / z.cummax().clip(lower=1)).min() - 1, 0)
            x["sharpe"] = (m - CASH).mean() / m.std() * 12 ** .5
            q.append(x)
        z = pd.DataFrame(q).median()
        rows.append({"name": n, **{k: round(float(v), 6) for k, v in z.items()}})
        print(f"{n:<24}", "  ".join(f"{lab} {z[f'c{a}']:+.1%}/{z[f'd{a}']:.0%}" for lab, (a, _) in SEG.items()), f" 20 年 {z.cagr:+.1%}/{z.mdd:.0%} 夏普 {z.sharpe:.2f} 最久没回本 {z.under / 12:.1f} 年 拿3年亏 {z.lose3:.0%}（最差 {z.worst3:.0%}）最差一年 {z.year:.0%} 5 万变成 {z.end:.0f} 万", flush=True)
    pd.to_pickle(dict(rows=rows, E=E), DIR / "ideas_final.pkl")


def save():
    """网页"研究 → 回测"用的几行，写进 reports/ideas.json。"""
    import json
    keep = {"三策略组合（今天页在跟的）": "三策略（现在跟的）", "A+简单，全放股票": "A 加简单做法", "一半 A+简单（防火门），一半国债": "一半股票一半国债", "一半 A+简单（防火门），一半黄金、标普、国债": "一半股票一半分散"}
    rows = {r["name"]: r for r in pd.read_pickle(DIR / "ideas_final.pkl")["rows"]}
    t = lambda name, a, b, c, say: dict(name=name, a=a, b=b, c=c, say=say)  # noqa: E731
    tests = [t("对照：简单做法 10 只", "+27.9% / −60%", "+8.3% / −34%", "+8.0% / −20%", "现在的做法"),
             t("机器学习选股（带防火门）", "+31.6% / −29%", "+22.4% / −40%", "+10.8% / −36%", "留下，开了纸上账户。第一格从 2008 年起；换股太勤，成本高"),
             t("最小市值", "+59.5% / −62%", "+29.3% / −46%", "+7.6% / −46%", "以前很猛，2017 年以后优势没了"),
             t("小市值 + 冷门", "+62.5% / −66%", "+25.1% / −45%", "+7.8% / −43%", "同上"),
             t("业绩变好 + 冷门", "+28.4% / −59%", "+14.8% / −31%", "+5.4% / −27%", "最近十年变差"),
             t("高股息", "+28.1% / −68%", "+7.7% / −34%", "+6.3% / −30%", "不如简单做法"),
             t("高股息 + 低波动", "+17.3% / −64%", "+12.4% / −31%", "+9.1% / −19%", "第一段差 10 个点"),
             t("挂低 2% 买", "+22.3% / −59%", "+6.3% / −34%", "+5.7% / −19%", "每段都更差：好股票买不到"),
             t("收盘卖，不在开盘卖", "+27.4% / −60%", "+8.3% / −35%", "+8.1% / −20%", "没有差别"),
             t("七种做法平分", "+25.4% / −30%", "+6.2% / −29%", "+13.2% / −11%", "前两段不如 A 加简单做法稳"),
             t("每月换到近一年最好的做法", "+9.3% / −49%", "+3.1% / −35%", "+11.6% / −27%", "最差，10 年没回本"),
             t("最便宜的 10 只可转债", "没有数据", "没有数据", "+8.4% / −35%", "从 2018 年起；不如全部可转债的平均"),
             t("月底月初、春节前后", "-", "-", "-", "方向都对，但不够可靠，不用")]
    out = {"date": "2026-12-24", "rows": [{**rows[a], "name": b} for a, b in keep.items()], "tests": tests}
    (risk.bm.ROOT / "reports" / "ideas.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def judge(n=5000, block=6):
    """甲、壬的夏普比对照高，是不是碰巧：把月份按 6 个月一段随机重抽 5000 次，看夏普差有多少次小于 0。"""
    D, B = pd.read_pickle(DIR / "ideas_assets.pkl"), pd.read_pickle(DIR / "ideas_blend.pkl")
    base = D["P"].mean(axis=1)
    half = pd.DataFrame({c: yearly(pd.concat([D["P"][c].rename("股"), D["A"]], axis=1).dropna(), {"股": .5, "国债": .5}) for c in D["P"]}).mean(axis=1)
    rng, sh = np.random.default_rng(0), lambda x: (x - CASH).mean(axis=0) / x.std(axis=0) * 12 ** .5  # noqa: E731
    T = len(base)
    idx = np.stack([(rng.integers(T, size=T // block + 1)[:, None] + np.arange(block)).ravel()[:T] % T for _ in range(n)], 1)
    for nm, x in {"A+简单和国债各半": half, **{k: v.mean(axis=1) for k, v in D["out"].items()}, "壬1 七种平分": B["A"].mean(axis=1), "壬2 追近一年最好的": B["B"].mean(axis=1)}.items():
        for lab, y in (("A+简单", base), ("和国债各半", half)):
            if nm.endswith("各半") and lab != "A+简单":
                continue
            z = pd.concat([x, y], axis=1).dropna().values
            i = idx[:len(z)] % len(z)
            d = sh(z[:, 0][i]) - sh(z[:, 1][i])
            print(f"{nm} 比 {lab}：夏普差 {sh(z[:, 0]) - sh(z[:, 1]):+.2f}，重抽后小于 0 的占 {(d < 0).mean():.1%}")


if __name__ == "__main__":
    {"fetch": fetch, "assets": assets, "us": us, "calendar": calendar, "blend": blend, "judge": judge, "final": final, "save": save}[sys.argv[1]]()
