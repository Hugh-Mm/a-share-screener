"""癸：可转债，每 4 周拿价格最低的 10 只。方案见 reports/ideas_20261224.md。

    python scripts/ideas_cb.py fetch      # 2017 年 3 月以来发行的全部可转债（同花顺列表，含已退市的）和日线（腾讯）
    python scripts/ideas_cb.py run
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from oos_fetch import DIR

NEW = DIR.parent / "new"
UA = {"User-Agent": "Mozilla/5.0", "Referer": "https://gu.qq.com/"}


def one(b):
    import requests
    code = ("sh" if b["bond_code"].startswith("11") else "sz") + b["bond_code"]
    a = pd.to_datetime(b["listing_date"], errors="coerce")
    if pd.isna(a) or a > pd.Timestamp.now():
        return code, None
    end, out = min(pd.to_datetime(b["expire_date"], errors="coerce") if pd.notna(pd.to_datetime(b["expire_date"], errors="coerce")) else pd.Timestamp("2030-01-01"), pd.Timestamp.now()), []
    while a < end:
        e = min(a + pd.Timedelta(days=900), end)
        for k in range(4):
            try:
                j = requests.get(f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={code},day,{a.date()},{e.date()},640,", headers=UA, timeout=15).json()["data"][code]
                break
            except Exception:
                time.sleep(.5 + k)
        else:
            return code, "失败"
        out += j.get("day", []) if isinstance(j, dict) else []
        a = e + pd.Timedelta(days=1)
    return code, [x[:6] for x in out]


def fetch():
    import requests
    L = requests.get("http://data.10jqka.com.cn/ipo/kzz/", headers={"User-Agent": "Mozilla/5.0"}, timeout=30).json()["list"]
    t0, rows, bad, none = time.time(), [], [], 0
    with ThreadPoolExecutor(8) as ex:
        for c, r in ex.map(one, L):
            if r == "失败":
                bad.append(c)
            elif not r:
                none += 1
            else:
                rows += [(c, *x) for x in r]
    d = pd.DataFrame(rows, columns=["code", "date", "open", "close", "high", "low", "vol"]).drop_duplicates(["code", "date"])
    d = d.assign(date=pd.to_datetime(d.date), **{k: d[k].astype(float) for k in ("open", "close", "high", "low", "vol")})
    d.to_parquet(NEW / "cb.parquet")
    pd.DataFrame(L)[["bond_code", "bond_name", "code", "listing_date", "expire_date", "issue_total"]].to_parquet(NEW / "cb_list.parquet")
    print(f"{d.code.nunique()} 只有日线，{none} 只没有，失败 {bad}，{len(d):,} 行，{d.date.min().date()} ~ {d.date.max().date()}，{time.time() - t0:.0f}s")


def run(cap=50000, N=10):
    """周末收盘排价格，第二天开盘买最便宜的 10 只，4 周看一次，跌出最便宜的 30 只才卖。佣金万 0.5、每笔最低 1 元，没有印花税，滑点 0.1%，10 张起买。"""
    d = pd.read_parquet(NEW / "cb.parquet")
    li = pd.read_parquet(NEW / "cb_list.parquet").assign(code=lambda x: np.where(x.bond_code.str.startswith("11"), "sh", "sz") + x.bond_code).set_index("code")
    O, C, V = (d.pivot(index="date", columns="code", values=k).sort_index() for k in ("open", "close", "vol"))
    ix = pd.read_parquet(DIR / "hs300.parquet").set_index("date").index
    days = pd.DatetimeIndex(ix).intersection(C.index)
    O, C, V = O.reindex(days), C.reindex(days), V.reindex(days)
    F = C.ffill()
    end = pd.to_datetime(li.expire_date.reindex(C.columns), errors="coerce").values
    age = C.notna().cumsum().values
    lastday = np.array([np.flatnonzero(C[c].notna().values)[-1] for c in C])                     # 最后一个交易日：之后按最后价格兑付
    o, c, f, v = O.values, C.values, F.values, V.fillna(0).values
    wk = days.to_period("W-FRI")
    W = [i for i in range(len(days) - 1) if wk[i + 1] != wk[i]]
    s0 = int(days.searchsorted(pd.Timestamp("2018-01-01")))
    left = (end[None, :] - days.values[:, None]) / np.timedelta64(365, "D")
    can = (age >= 20) & np.isfinite(c) & (v > 0) & ~(left < 1)                                       # 上市满 20 天、当天有成交、离到期还有 1 年以上
    print("每个调仓日可选的只数", {str(days[t].year): int(can[t].sum()) for t in W[::52] if t >= s0})
    res = []
    for off in range(4):
        cash, pos, buy, sell, cv = float(cap), {}, [], set(), []
        R = [t for t in W if t >= s0 - 5][off::4]
        for t in range(s0, len(days)):
            for j in list(pos):
                if t > lastday[j]:                                                       # 退市、赎回、到期：按最后成交价
                    cash += pos.pop(j) * f[t, j]
                    sell.discard(j)
            for j in list(sell):
                if np.isfinite(o[t, j]):
                    x = pos.pop(j) * o[t, j] * .999
                    cash += x - max(x * 5e-5, 1)
                    sell.discard(j)
            eq = cash + sum(n * f[t - 1, j] for j, n in pos.items())
            for j in buy:
                if len(pos) < N and np.isfinite(o[t, j]) and j not in pos:
                    n = int(min(eq / N, cash - 1) / (o[t, j] * 1.001) // 10 * 10)
                    if n >= 10:
                        x = n * o[t, j] * 1.001
                        cash -= x + max(x * 5e-5, 1)
                        pos[j] = n
            buy = []
            cv.append(cash + sum(n * f[t, j] for j, n in pos.items()))
            if t in R or (t == s0 and not pos):
                r = np.argsort(np.where(can[t], c[t], np.inf), kind="stable")[:3 * N]
                sell |= {j for j in pos if j not in set(r)}
                buy = [j for j in r if j not in pos][:N - len(pos) + len(sell)]
        res.append(pd.Series(cv, index=days[s0:]) / cap)
    allm = (F.pct_change().where(pd.DataFrame(can, index=days, columns=C.columns).shift(1).fillna(False).astype(bool))).mean(axis=1)[s0:]
    pd.to_pickle(dict(cv=res, all=allm), DIR / "ideas_cb.pkl")
    y = (days[-1] - days[s0]).days / 365.25
    print(f"最便宜 10 只：年化 {np.median([x.iloc[-1] ** (1 / y) - 1 for x in res]):+.1%}（{min(x.iloc[-1] ** (1 / y) - 1 for x in res):+.1%}~{max(x.iloc[-1] ** (1 / y) - 1 for x in res):+.1%}）回撤 {np.median([(x / x.cummax() - 1).min() for x in res]):.0%}")
    e = (1 + allm).cumprod()
    print(f"全部可转债平均（不算成本）：年化 {e.iloc[-1] ** (1 / y) - 1:+.1%} 回撤 {(e / e.cummax() - 1).min():.0%}")
    x = res[0]
    print("逐年", {int(k): f"{v:+.0%}" for k, v in (x.resample("YE").last() / x.resample("YE").last().shift(1).fillna(1) - 1).rename(lambda q: q.year).items()}, "最低点", (x / x.cummax() - 1).idxmin().date())


if __name__ == "__main__":
    {"fetch": fetch, "run": run}[sys.argv[1]]()
