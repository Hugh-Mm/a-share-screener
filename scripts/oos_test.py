"""三个策略的规则原样不动，拿"没见过的数据"再考一次。只研究，不改规则。

    python scripts/oos_fetch.py ...                 # 先下载（见该文件）
    python scripts/oos_test.py build pre|old|full   # pre：2005-06 ~ 2010-12，从 2007 年起算；old：2010-03 ~ 2016-12，从 2011 年起算；full：2016 年至今，从 2017 年起算。都含后来退市的
    python scripts/oos_test.py prep pre|old|full
    python scripts/oos_test.py run pre|old|full [active|names|nost]
    python scripts/oos_test.py publish              # 写 reports/backtest_main.json（网页"回测"页用）
规则是用 2017 年以后的数据挑出来的，所以 2011–2016 是真正的样本外：里面有 2011 熊市、2013 钱荒、2015 股灾、2016 熔断。
和正式回测的差别：
  退市股和当时的老行情用新浪的真实收盘价、官方涨跌幅（已按除权、配股处理）、真实换手率；退市股没有开高低，用收盘价代替（涨停收盘当买不进，跌停收盘当卖不出）
  新浪 2019 年下半年起的价格是收盘前几分钟的快照，单日涨跌会差一点，但累计没有偏差（拿在市股票核对过）；
  换成更接近真实收盘的算法重跑，各策略年化最多差 0.24 个点，结论不变，所以没有改（2026-12-24）
  退市股最后一天收盘后，还没卖掉的按最后价格卖出
  ST：不用现在的名字（那是偷看未来），改成从价格推断——近 120 天没有一天涨跌超过 5.3%，且至少 3 天正好收在 5% 的涨跌停价上
  总市值用当时财报里的股本，不用现在的股本倒推（2026-12-24 起 2017 年以后那段也这样算）
  解禁：新浪的日历从 2015 年开始，更早的由同花顺股本变动表推出来（2015–2017 年核对过：98% 对得上，股数之比 1.00）
  pre：同花顺不复权日线 + 分红送转记录算真实涨跌；股权分置改革那天按流通股东多拿到的股数补回；流通股本来自股本变动表。2010-03 以后和新浪官方数据核对过
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import backtest_main as bm
import small_account as sa
from oos_fetch import CACHE, DIR, dead_codes, old_codes
from screener import fundpanel, store

REAL = store.DATA
np.seterr(all="ignore")
SPAN = {"pre": ("2005-06-01", "2010-12-31", "2007-01-01"), "precap": ("2005-06-01", "2010-12-31", "2007-01-01"), "old": ("2010-03-01", "2016-12-31", "2011-01-01"), "full": ("2016-01-04", "2099-01-01", "2017-01-01")}      # 数据起止、开始算成绩的日子
HALVES = {"pre": (("2007-01-01", "2008-12-31"), ("2009-01-01", "2010-12-31")), "precap": (("2007-01-01", "2008-12-31"), ("2009-01-01", "2010-12-31")), "old": (("2011-01-01", "2013-12-31"), ("2014-01-01", "2016-12-31"))}


def one_stock(c, dead, a, b):
    """返回 (日线, 真实收盘 px, 因子, 流通股本, 财报)；没有数据返回 None。"""
    f = DIR / "real" / f"{c}.parquet"
    if not f.exists():
        return None
    r = pd.read_parquet(f)
    if r.empty:
        return None
    r["date"] = pd.to_datetime(r["date"])
    r = r[(r.amt.abs() > 0) & (r.px > 0)].drop_duplicates("date").sort_values("date")
    r = r[(r.date >= a) & (r.date <= b)].set_index("date")
    if len(r) < 30:
        return None
    chg = r.chg.values.copy()
    chg[0] = 0.0
    raw = r.px.pct_change().values                                  # 官方涨跌幅偶尔缺（为 0 而价格变了）：小幅变动用价格自己算
    miss = (np.abs(chg) < 1e-9) & (np.abs(raw) > 1e-3) & (np.abs(raw) < .11)
    chg[miss] = raw[miss]
    P = r.px.values[0] * np.cumprod(1 + chg)
    fac = P / r.px.values
    o = pd.DataFrame({"date": r.index, "code": c, "open": P, "high": P, "low": P, "close": P, "volume": r.amt.values / r.px.values / 100})
    k = DIR / "raw" / f"{c}.parquet"
    if not dead and k.exists():
        t = pd.read_parquet(k).drop_duplicates("date").set_index("date").reindex(r.index)
        ok = (t.close > 0).values
        m = np.where(ok, P / t.close.values, np.nan)                # 同花顺的开高低 → 按同一天收盘对齐
        for x in ("open", "high", "low"):
            v = t[x].values * m
            o[x] = np.where(np.isfinite(v) & (v > 0), v, P)
        o["high"], o["low"] = o[["open", "high", "close"]].max(axis=1), o[["open", "low", "close"]].min(axis=1)
    fs = pd.Series(np.where(r.turn > 0, o.volume.values * 100 / (r.turn.values / 1e4), np.nan), index=r.index)
    g = DIR / "fin" / f"{c}.parquet"
    fin = pd.read_parquet(g).assign(code=c) if g.exists() else None
    return o, pd.Series(r.px.values, index=r.index), pd.Series(fac, index=r.index), fs, fin


def equity_table(c):
    """股本变动表，从早到晚：date、why、total_a、float_a（流通 A 股，缺的沿用上一条）。没有返回 None。"""
    f = DIR / "pre_equity" / f"{c}.parquet"
    if not f.exists():
        return None
    e = pd.read_parquet(f).iloc[::-1]
    e["date"] = pd.to_datetime(e["date"])
    e = e.sort_values("date", kind="stable").reset_index(drop=True)
    e["float_a"] = e["float_a"].ffill()
    return e[e["float_a"] > 0]


def early_unlocks(codes, before="2015-01-01"):
    """2015 年以前的解禁：股本变动表里因为"受限 / 限售 / 配售股份上市"多出来的流通股。"""
    o = []
    for c in codes:
        e = equity_table(c)
        if e is None or len(e) < 2:
            continue
        add = e["float_a"].diff()
        m = e["why"].str.contains("股份上市|限售|配售") & ~e["why"].str.startswith("A股上市") & (add > 0) & (e["date"] < before)
        o.append(pd.DataFrame({"code": c, "date": e["date"][m], "shares": add[m], "mv": np.nan, "ann_date": e["date"][m] - pd.Timedelta(days=365)}))
    return pd.concat(o, ignore_index=True)


def one_pre(c, dead, a, b):
    """2005–2010 年的一只股票，返回的东西和 one_stock 一样。"""
    import fix_adjust
    f, e = DIR / ("pre_dead" if dead else "pre_raw") / f"{c}.parquet", equity_table(c)
    if not f.exists() or e is None:
        return None
    t = pd.read_parquet(f)
    t["date"] = pd.to_datetime(t["date"])
    t = t[(t.close > 0) & (t.volume > 0) & (t.date >= a) & (t.date <= b)].drop_duplicates("date").sort_values("date").set_index("date")
    if len(t) < 30:
        return None
    R, d = t.close.values.astype(float), pd.DatetimeIndex(t.index)
    bonus = pd.read_parquet(DIR / "pre_bonus" / f"{c}.parquet")
    h = DIR / "pre_hfq" / f"{c}.parquet"                             # 只有配过股的才下载：配股那天的除权用它
    H = pd.read_parquet(h).drop_duplicates("date").set_index("date").close.reindex(d).values if h.exists() else None
    r, ev, bad = fix_adjust.true_returns(d, R, np.full(len(R), .10), bonus, H)
    fix = []
    for i in np.flatnonzero(e["why"].str.contains("股权分置") & ~e["why"].str.contains("受限")):       # 股权分置改革：流通股东白拿的股份，当天不设涨跌停，也没有除权参考价
        if i == 0:
            continue
        k, t0 = e["float_a"].iloc[i] / e["float_a"].iloc[i - 1], int(d.searchsorted(e["date"].iloc[i]))
        if 0 < t0 < len(d) and (d[t0] - e["date"].iloc[i]).days <= 10 and 1.02 < k < 3:
            q = bonus[(bonus.ex_date - d[t0]).abs() <= pd.Timedelta(days=3)].q.sum() if len(bonus) else 0.0
            raw = r[t0]
            r[t0] = (1 + r[t0]) * max(k / (1 + q), 1.0) - 1
            fix.append((c, d[t0], k, q, raw, r[t0]))
    if CAP:                                                          # precap：每天涨跌最多算 10.5%，看结果是不是靠停牌重组后复牌暴涨撑起来的
        r = np.clip(r, -.105, .105)
    P = R[0] * np.cumprod(1 + r)
    fac = P / R
    o = pd.DataFrame({"date": d, "code": c, **{x: t[x].values * fac for x in ("open", "high", "low")}, "close": P, "volume": t.volume.values})
    fs = pd.Series(e["float_a"].values, index=e["date"]).groupby(level=0).last()
    fs = fs.reindex(fs.index.union(d)).ffill().bfill().reindex(d)
    g = DIR / "fin" / f"{c}.parquet"
    PRE_LOG.append((c, int(ev.sum()), [(d[i], float(r[i])) for i in np.flatnonzero(bad) if all(d[i] != x[1] for x in fix)], fix))
    return o, pd.Series(R, index=d), pd.Series(fac, index=d), fs, pd.read_parquet(g).assign(code=c) if g.exists() else None


PRE_LOG, CAP = [], False


def steps(x, tol):
    m = x.rolling(9, center=True, min_periods=3).median().dropna()
    out, last = {}, None
    for i, (d, a) in enumerate(zip(m.index, m.values)):
        if last is None or abs(a / last - 1) > tol:
            last = float(np.median(m.values[i:i + 5]))
            out[d] = last
    return out


def build(kind):
    t0 = time.time()
    global CAP
    CAP = kind == "precap"
    a, b = (pd.Timestamp(x) for x in SPAN[kind][:2])
    out = DIR / kind
    shutil.rmtree(out, ignore_errors=True)
    for x in ("daily", "meta", "fundamentals"):
        (out / x).mkdir(parents=True)
    dead = [c for c in dead_codes() if c not in ("sh688688",)]
    todo = [(c, True) for c in dead] + ([(c, False) for c in old_codes()] if kind != "full" else [])
    with ThreadPoolExecutor(4) as ex:
        R = [x for x in ex.map(lambda q: (one_pre if kind.startswith("pre") else one_stock)(*q, a, b), todo) if x is not None]
    print(f"{kind}：{len(todo)} 只里有数据的 {len(R)}，{time.time() - t0:.0f}s", flush=True)
    day = pd.concat([x[0] for x in R], ignore_index=True)
    cap, hist, fac_end, sh, fin, scale, px_end = [], [], {}, [], [], [], {}
    for o, px, fac, fs, fi in R:
        c = o.code.iat[0]
        for d, v in steps(fac, .003).items():
            hist.append((c, d, "factor", v))
        for d, v in steps(fs, .01).items():
            hist.append((c, d, "fshares", v))
        fac_end[c], px_end[c] = float(fac.iloc[-1]), float(px.iloc[-1])
        fl = float(fs.dropna().iloc[-1]) if fs.notna().any() else np.nan
        tot = fl
        if fi is not None and len(fi):
            fi = fi.sort_values("period")
            q = fi.dropna(subset=["cap"])
            q = q[(q.cap > 0) & (q.period <= b)]
            if len(q):
                tot = float(q.cap.iloc[-1])
                f_p = fac.reindex(fac.index.union(q.period)).ffill().bfill().reindex(q.period).values
                scale.append(pd.DataFrame({"code": c, "when": q.period.values, "v": tot * f_p / (fac_end[c] * q.cap.values)}))
            fin.append(fi[fi.period >= ("2003-01-01" if kind.startswith("pre") else "2006-01-01")])
        sh.append((c, fl, tot))
    M = {"shares": pd.DataFrame(sh, columns=["code", "float_shares", "total_shares"]),
         "factors": pd.DataFrame({"code": list(fac_end), "factor": list(fac_end.values()), "raw_close": [px_end[c] for c in fac_end], "last_date": ""}),
         "shares_hist": pd.DataFrame(hist, columns=["code", "date", "kind", "value"]), "universe": pd.DataFrame({"code": list(fac_end), "name": ""})}
    fin = pd.concat(fin, ignore_index=True)
    ind_ = pd.read_parquet(REAL / "meta" / "industry.parquet")
    if kind != "full":
        ix = pd.read_parquet(DIR / "hs300.parquet")
        ix = ix[(ix.date >= a) & (ix.date <= b)]
    else:
        ix = pd.read_parquet(REAL / "meta" / "index.parquet")
        for k in ("shares", "factors", "shares_hist", "universe"):
            x = pd.read_parquet(REAL / "meta" / f"{k}.parquet")
            if k == "universe":
                x = x.assign(name="")                                # 不看现在的名字
            M[k] = pd.concat([x, M[k][~M[k].code.isin(set(x.code))]], ignore_index=True)
        f0 = pd.read_parquet(REAL / "fundamentals" / "fin_q.parquet")
        fin = pd.concat([f0, fin[~fin.code.isin(set(f0.code))][f0.columns]], ignore_index=True)
        scale += live_scale(M)
        have = pd.read_parquet(REAL / "daily" / "2017.parquet", columns=["code"]).code.unique()
        day = day[~day.code.isin(set(have))]
        pd.concat([pd.read_parquet(p) for p in sorted((REAL / "daily").glob("*.parquet"))] + [pd.read_parquet(p) for p in sorted((REAL / "daily" / "2026").glob("*.parquet"))] + [day], ignore_index=True)[store.COLS].to_parquet(out / "daily" / "2016.parquet", index=False)
    if kind != "full":
        day[store.COLS].to_parquet(out / "daily" / f"{a.year}.parquet", index=False)
    pd.concat(scale).to_parquet(out / "scale.parquet") if scale else None
    for k, x in M.items():
        if "last_date" in x:
            x = x.drop(columns="last_date")
        if "date" in x:
            x = x.assign(date=pd.to_datetime(x["date"]))
        x.to_parquet(out / "meta" / f"{k}.parquet", index=False)
    ind_.to_parquet(out / "meta" / "industry.parquet", index=False)
    ix.to_parquet(out / "meta" / "index.parquet", index=False)
    fin.drop(columns=[x for x in ("cap",) if x in fin]).to_parquet(out / "fundamentals" / "fin_q.parquet", index=False)
    for k in ("unlock", "forecast", "holders", "pledge"):
        shutil.copy(REAL / "fundamentals" / f"{k}.parquet", out / "fundamentals" / f"{k}.parquet")
    if kind != "full":
        f = out / "fundamentals" / "unlock.parquet"
        u, x = pd.read_parquet(f), early_unlocks(sorted(fac_end))
        pd.concat([x.astype({c: u[c].dtype for c in u if c in x}), u], ignore_index=True)[list(u.columns)].to_parquet(f, index=False)
        print(f"补上 2015 年以前的解禁 {len(x)} 次")
    print(f"日线 {len(day)} 行，{day.code.nunique()} 只；财报 {len(fin)} 行；{time.time() - t0:.0f}s")


def live_scale(M):
    """现在还在市的：每个报告期"按当时股本算的总市值"和"按现在股本倒推的"差多少倍。股本单位各家不同（面值不都是 1 元），所以只用它的相对变化。"""
    f0 = M["factors"].set_index("code")["factor"]
    dead, out = set(dead_codes()), []
    fs = [p for k in ("fin", "cap") for p in sorted((DIR / k).glob("*.parquet")) if p.stem in f0.index and p.stem not in dead]
    cap = pd.concat([pd.read_parquet(p, columns=["period", "cap"]).assign(code=p.stem) for p in fs], ignore_index=True).dropna()
    cap = cap[(cap.cap > 0) & (cap.period >= "2014-01-01")].sort_values(["code", "period"])
    when = pd.DatetimeIndex(sorted(cap.period.unique()))
    F = pd.concat([M["shares_hist"].assign(date=pd.to_datetime(M["shares_hist"]["date"]))]).query("kind == 'factor'")
    w = F.pivot(index="date", columns="code", values="value").sort_index()
    w = w.reindex(w.index.union(when)).ffill().bfill().reindex(when)
    cap["f"] = w.stack().reindex(pd.MultiIndex.from_arrays([cap.period, cap.code])).values
    last = cap.groupby("code")[["cap", "f"]].transform("last")
    cap["v"] = last.cap * cap.f / (last.f * cap.cap)
    x = cap[np.isfinite(cap.v) & (cap.v > 0)]
    print(f"总市值修正：{x.code.nunique()} 只；修正幅度超过 10% 的报告期占 {((x.v - 1).abs() > .1).mean():.0%}，中位 {x.v.median():.3f}")
    out.append(x.rename(columns={"period": "when"})[["code", "when", "v"]])
    return out


def point(kind):
    """让所有模块改读这份数据。"""
    d = DIR / kind
    store.DATA, store.DAILY, store.META, fundpanel.FUND = d, d / "daily", d / "meta", d / "fundamentals"
    ld = store.load_daily
    store.load_daily = lambda start="", **k: ld("2005-01-01", **k)
    sa.START = SPAN[kind][2]
    bm.BASE = d
    f = d / "scale.parquet"
    if f.exists():                                                   # 总市值按当时的股本修正（代码里用的是"现在的股本"）
        t = pd.read_parquet(f).drop_duplicates(["code", "when"], keep="last")
        w = t.pivot(index="when", columns="code", values="v").sort_index()
        old = fundpanel._asof_wide

        def asof(df, col, dates, codes, when="avail"):
            o = old(df, col, dates, codes, when)
            if col not in ("yoy", "equity", "ttm"):
                return o
            dates = pd.DatetimeIndex(dates)
            k = w.copy()
            k.index = pd.DatetimeIndex(k.index).astype(dates.dtype)
            return o * k.reindex(k.index.union(dates)).ffill().reindex(dates).reindex(columns=codes).fillna(1.0).values
        fundpanel._asof_wide = asof


def st_mask(kind):
    """从价格推断 ST。"""
    from screener import strategy
    df = store.load_daily(real=False)
    c = strategy.to_wide(df[["date", "code", "open", "high", "low", "close", "volume"]])["close"]
    fac = store.hist_wide("factor", c.index, c.columns)
    F = c.ffill()
    r = (c / F.shift(1) - 1)
    px, p0 = (c / fac).round(2), (F.shift(1) / fac)
    hit = ((px - (p0 * 1.05)).abs() < .0061) | ((px - (p0 * .95)).abs() < .0061)
    st = (r.abs().rolling(120, min_periods=20).max() <= .053) & (hit & (r.abs() > .04)).rolling(120, min_periods=20).sum().ge(3)
    return st.values, list(c.columns), c.index


def prep(kind):
    import best_grid as bg
    import short_factors as sf
    t0 = time.time()
    point(kind)
    bg.CACHE, sf.CACHE = DIR / kind / "best.pkl", DIR / kind / "short_cache.pkl"
    bg.prep()
    sf.prep()
    st, codes, dates = st_mask(kind)
    K = pd.read_pickle(bg.CACHE)
    assert list(K["codes"]) == codes and (K["D"]["dates"] == dates).all()
    C0 = K["D"]["O"]
    n, m = C0.shape
    last = np.array([np.flatnonzero(np.isfinite(C0[:, j]))[-1] if np.isfinite(C0[:, j]).any() else -1 for j in range(m)])
    dead = set(dead_codes())
    tail = [(j, i) for j, i in enumerate(last) if 0 <= i < n - 1 and codes[j] in dead]
    S = pd.read_pickle(sf.CACHE)
    # 独立思考要排除的是静水回踩真正用的因子池（和实盘 duli.scan 一样）。short_factors 自己算的那份股票范围不同，只有 77% 重合（2026-12-24 对照实盘查出）
    S["js"] = K["univ"] & (K["rp"] <= .10)
    for D_, ks in ((K["D"], "OHC"), (S, "OHLCT")):                   # 读出来的数组可能只读，先复制
        for k in ks:
            D_[k] = np.array(D_[k])
    for j, i in tail:                                               # 退市后还没卖掉的：按最后价格卖得出去
        e = min(n, i + 71)
        for A in (K["D"]["O"], K["D"]["H"], K["D"]["C"], S["O"], S["H"], S["L"], S["C"]):
            A[i + 1:e, j] = A[i, j] if np.isfinite(A[i, j]) else K["D"]["C"][i, j]
        S["H"][i + 1:e, j] *= 1.001                                  # 不当成一字板
        S["T"][i + 1:e, j] = True
    if kind != "full":
        K["D"]["lim"] = np.full(m, .10)
    pd.to_pickle(st, DIR / kind / "st.pkl")
    pd.to_pickle(K, bg.CACHE)
    pd.to_pickle(S, sf.CACHE)
    i0 = K["D"]["start_i"]
    print(f"{kind} 准备好：{m} 只 × {n} 天，退市处理 {len(tail)} 只；推断为 ST 的平均每天 {st[i0:].sum(1).mean():.0f} 只；{time.time() - t0:.0f}s")


def run(kind, use_st=True, only=None):
    """only='active'：去掉退市股，再跑一次，差别就是退市股造成的。only='names'：退回原来的做法（没有退市股，按现在的名字排除 ST），应当复现正式回测。"""
    t0 = time.time()
    patch(kind, use_st, only)
    d, js, an, jc, ac = bm.part1()
    return report(kind, use_st, only, t0, d, js, an, jc, ac)


def patch(kind, use_st=True, only=None):
    """换成这份数据，并在读缓存时套上"当时能不能买"的条件（book_test.py 也用）。"""
    point(kind)
    if kind in HALVES:
        sa.TRAIN, sa.VALID = HALVES[kind]
    rp = pd.read_pickle
    st = rp(DIR / kind / "st.pkl")
    ok = None

    def rd(p):
        nonlocal ok
        x = rp(p)
        if "filt" in x or "Ucnt" in x:
            z = ~st if use_st and only != "names" else np.ones_like(st)
            if only:
                z = z & ~np.isin(np.array(x["codes"]), list(dead_codes()))[None]
            if only == "names":
                nm = pd.read_parquet(REAL / "meta" / "universe.parquet").set_index("code")["name"].reindex(x["codes"]).fillna("")
                z = z & ~(nm.str.upper().str.contains("ST") | nm.str.contains("退")).values[None]
            for k in ("filt", "univ", "U"):
                if k in x:
                    x[k] = x[k] & z
        return x
    bm.pd.read_pickle = rd
    nm = pd.concat([pd.read_parquet(REAL / "meta" / "universe.parquet"), pd.read_parquet(DIR / "dead_list.parquet")[["code", "name"]]]).drop_duplicates("code")
    rm = store.read_meta
    store.read_meta = lambda k: nm if k == "universe" else rm(k)     # 展示用真名（准备数据时用空名，免得偷看谁后来 ST）


def report(kind, use_st, only, t0, d, js, an, jc, ac):
    bm.G.clear()
    sa.G.clear()
    dl, dc = bm.part2(d)
    mx, m2 = bm.summ(bm.combo(d, jc, dc, ac), d), bm.summ(bm.combo(d, None, dc, ac), d)
    ix = store.read_meta("index").set_index("date")["close"].astype(float)
    ix.index = pd.to_datetime(ix.index)
    hs = bm.summ([ix.reindex(d).ffill().bfill().values], d)
    rows = {"三策略组合": mx, "两策略组合": m2, "静水回踩": (js["summary"], js["yearly"]), "独立思考": (dl["summary"], dl["yearly"]), "压舱石": (an["summary"], an["yearly"]), "沪深300": hs}
    lab = f"{kind}{'' if use_st else ' 不排 ST'}{' 只看现在还在的' if only == 'active' else ' 原来的做法' if only else ''}"
    print(f"== {lab}  {d[0].date()} ~ {d[-1].date()}")
    P = lambda x: "-" if x is None or not np.isfinite(x) else f"{x * 100:+.1f}%"  # noqa: E731
    for n, x in rows.items():
        s, y = x[0], x[1]
        print(f"{n}：年化 {P(s['cagr'])} 前半 {P(s['train'])} 后半 {P(s['valid'])} 回撤 {P(s['mdd'])} 夏普 {s['sharpe']:.2f} | " + " ".join(f"{k}:{P(v)}" for k, v in y.items()))
    for x in (js, dl, an):
        t = x["trade_stats"]
        print(f"{x['name']} {t['交易数']:.0f} 笔 胜率 {P(t['胜率'])} 平均 {P(t['平均收益'])}")
    print("压舱石买过：", [(q["code"], q["buy"], q["sell"], q["ret"]) for q in an["trades"]])
    print("独立思考换条件：", [(v["name"], P(v["cagr"]), P(v["mdd"])) for v in dl["vary"]], "轮数", dl["rounds"])
    print("静水换条件：", [(v["name"], P(v["cagr"])) for v in js["vary"]])
    keep = {n: {"summary": {k: v for k, v in x[0].items()}, "yearly": x[1]} for n, x in rows.items()}
    (DIR / kind / f"res{'' if use_st else '_nost'}{'_' + only if only else ''}.json").write_text(json.dumps(keep, ensure_ascii=False, default=float))
    pd.to_pickle(dict(d=d, js=jc, dl=dc, an=ac), DIR / kind / f"curves{'' if use_st else '_nost'}{'_' + only if only else ''}.pkl")
    print(f"{time.time() - t0:.0f}s")


def publish():
    """用修正后的数据重算 reports/backtest_main.json / .md，并附上没见过的年份（2007–2010、2011–2016）的结果。三段都要先跑过 run 和 oos_simple.py。"""
    patch("full")
    ks = ("cagr", "train", "valid", "mdd", "sharpe")
    R, per = {}, {}
    for kind in ("pre", "old", "full"):
        R[kind] = {n: {k: v["summary"][k] for k in ks} | {"yearly": v["yearly"]} for n, v in json.loads((DIR / kind / "res.json").read_text()).items()}
        q = pd.read_pickle(DIR / kind / "simple_stats.pkl")          # 简单做法（oos_simple.py）：三因子排名拿 20 只，4 个起始周取平均
        R[kind]["简单做法"] = {k: float(q[k]) for k in ks} | {"yearly": None}
        d = pd.read_pickle(DIR / kind / "curves.pkl")["d"]
        per[kind] = [str(d[0].date()), str(d[-1].date())]
    cut = lambda z: {k: z[k] for k in ks}  # noqa: E731
    for kind in ("pre", "old", "full"):                              # A、B、C（oos_abc.py）：信号多时在前 10 名里随机挑，取中位数
        f = bm.ROOT / "reports" / "backtest.json" if kind == "full" else DIR / kind / "rep" / "reports" / "backtest.json"
        for x in json.loads(f.read_text(encoding="utf-8"))["strategies"]:
            if x["key"] != "O":
                R[kind][x["name"]] = {k: x["summary"][k] for k in ks} | {"yearly": None}
    names = [n for n in R["old"] if n != "沪深300"] + ["沪深300"]
    bm.OOS = {"period": per["old"], "period_pre": per["pre"], "rows": [{"name": n, **R["old"][n], "pre": R["pre"][n], "now": cut(R["full"][n])} for n in names]}
    bm.main()


if __name__ == "__main__":
    if sys.argv[1] == "publish":
        publish()
        sys.exit()
    k, a = sys.argv[1:3]
    if k == "build":
        build(a)
    elif k == "prep":
        prep(a)
    else:
        run(a, use_st="nost" not in sys.argv, only=next((x for x in ("active", "names") if x in sys.argv), None))
