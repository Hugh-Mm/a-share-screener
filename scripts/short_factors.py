"""短线因子、个股事件、买入时机、日历规律测试。

    python scripts/short_factors.py prep       # 建缓存（约 40 秒）
    python scripts/short_factors.py factor     # 单个短线因子，持有 1/3/5/10 天
    python scripts/short_factors.py event      # 个股事件
    python scripts/short_factors.py timing     # 大盘时机 + 日历
    python scripts/short_factors.py merge      # 两种恐慌信号合并：小账户、随机对照、恐慌日加新因子
股票池：非 ST、上市满 120 天、20 日均成交额 ≥ 3000 万、流通市值 ≥ 20 亿、不含创业板。
信号日收盘决定，第二天开盘买（开盘涨停不买），第 h 个交易日收盘卖（第 1 天 = 买入日；T+1，所以 h 最少为 2）。
成本一买一卖 0.3%。训练期 2017–2022，验证期 2023 至今。缓存目录 COMBO_CACHE。
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CACHE = Path(os.environ.get("COMBO_CACHE", tempfile.gettempdir())) / os.environ.get("SHORT_CACHE", "short_cache.pkl")
COST = 0.003
HS = (2, 3, 5, 10)
np.seterr(all="ignore")
G = {}


def pq(x, nd=2):
    return "-" if not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def prep():
    from screener import fundpanel, sources, store, strategy
    from screener import indicators as ind
    t0 = time.time()
    w = strategy.to_wide(store.load_daily("2016-01-01"))
    c, o, h, l, v = (w[k] for k in ("close", "open", "high", "low", "volume"))
    codes, dates = list(c.columns), c.index
    n, m = c.shape
    fac = store.read_meta("factors").set_index("code")["factor"].reindex(codes).values
    sh = store.read_meta("shares").set_index("code").reindex(codes)
    im = store.read_meta("industry").drop_duplicates("code").set_index("code").industry.reindex(codes).fillna("?")
    nm = store.read_meta("universe").set_index("code")["name"].reindex(codes).fillna("")
    st = (nm.str.upper().str.contains("ST") | nm.str.contains("退")).values
    if os.environ.get("KEEP_ST"):          # 稳健性检验：把"现在是 ST"的股票放回去（回测时并不知道它以后会 ST）
        st = np.zeros(len(codes), bool)
    cy = np.array([x[2:5] in ("300", "301", "302") for x in codes])
    LIM = np.broadcast_to(np.array([sources.limit_pct(x, "") for x in codes]), (n, m)).copy()
    LIM[np.ix_(dates < pd.Timestamp("2020-08-24"), cy)] = 0.10
    F, pc = c.ffill(), ind.prev_valid(c)
    r = c / pc - 1
    qfq = c / fac
    fmv, tmv = fundpanel.float_mv(qfq.ffill()), qfq.ffill() * sh.total_shares.values
    val = v * 100 * qfq
    amt = val.rolling(20, min_periods=10).mean()
    turn = val / fmv
    liq = (c.notna().cumsum() > 120) & c.notna() & ~st & (amt >= 3e7)
    U = (liq & (fmv >= 2e9)).values & ~cy[None]
    Ucnt = (liq & (fmv >= 1e9)).values
    dt = (r.values <= -LIM + .003)
    zt = (r.values >= LIM - .003)
    ndt = np.r_[0, (Ucnt[:-1] & dt[1:]).sum(1)]
    rm = r.where(Ucnt)
    mk = rm.mean(axis=1)
    roll = lambda x, k, q=.7: x.rolling(k, min_periods=int(k * q))  # noqa: E731
    imean = lambda x: x.where(Ucnt).T.groupby(im.values).transform("mean").T  # noqa: E731
    r5, r3, r20 = F / F.shift(5) - 1, F / F.shift(3) - 1, F / F.shift(20) - 1
    on, intr = o / pc - 1, c / o - 1
    vol20 = roll(r, 20).std()
    # 市场模型残差（60 日 beta）
    mkw = pd.DataFrame(np.broadcast_to(mk.values[:, None], (n, m)), index=dates, columns=codes).where(r.notna())
    beta = (roll(r * mkw, 60).mean() - roll(r, 60).mean() * roll(mkw, 60).mean()) / roll(mkw, 60).var(ddof=0)
    res = r - beta.shift(1) * mkw
    tp = (h + l + c) / 3
    vwap = lambda k: roll(tp * turn, k).sum() / roll(turn.where(tp.notna()), k).sum()  # noqa: E731
    rng = (h - l)
    dn = (r < 0).astype(np.int16).values
    streak = np.zeros((n, m), np.int16)
    for t in range(1, n):
        streak[t] = np.where(dn[t] == 1, streak[t - 1] + 1, 0)
    print(f"基础 {time.time() - t0:.0f}s", flush=True)
    fx = {"今日涨幅": r, "今日日内涨幅": intr, "今日隔夜涨幅": on, "3日涨幅": r3, "5日涨幅": r5, "收盘位置(靠近最高)": (c - l) / rng.where(rng > 0),
          "今日下影线": (np.minimum(o, c) - l) / pc, "今日上影线": (h - np.maximum(o, c)) / pc, "今日振幅": rng / pc,
          "今日量/5日均量": v / v.shift(1).rolling(5, min_periods=3).mean(), "今日换手/20日均": turn / roll(turn, 20).mean(),
          "5日换手": turn.rolling(5, min_periods=3).mean(), "5日涨幅-行业": r5 - imean(r5), "今日涨幅-行业": r - imean(r),
          "行业5日涨幅": imean(r5), "行业今日涨幅": imean(r), "连跌天数": pd.DataFrame(streak, index=dates, columns=codes).where(c.notna()),
          "60日涨停次数": pd.DataFrame(zt.astype(float), index=dates, columns=codes).rolling(60, min_periods=30).sum(),
          "特质波动(20日)": roll(res, 20).std(), "Beta(60日)": beta, "特质5日涨幅": res.rolling(5, min_periods=4).sum(),
          "收益偏度(20日)": roll(r, 20).skew(), "波动收缩(5/20日)": r.rolling(5, min_periods=4).std() / vol20,
          "离20日成本线": c / vwap(20) - 1, "离60日成本线": c / vwap(60) - 1,
          "下跌日成交占比(20日)": roll(turn.where(r < 0, 0.0).where(r.notna()), 20).sum() / roll(turn, 20).sum(),
          "隔夜减日内(20日)": roll(on - intr, 20).sum(), "离250日高点": F / h.rolling(250, min_periods=120).max() - 1,
          "离60日低点": F / l.rolling(60, min_periods=40).min() - 1, "今日成交额": val}
    fin = fundpanel._read("fin_q").sort_values(["code", "period"]).copy()
    fin["avail"] = fin.period.map(fundpanel.avail_date)
    g = fin.groupby("code")
    fin["yoy"] = fin.dedt_q - g.dedt_q.shift(4)
    fin["ttm"] = g.np_q.rolling(4).sum().values
    neg = fin.dedt_q < 0
    fin["l2"] = (neg & neg.groupby(fin.code).shift(1, fill_value=False)).astype(float)
    A = lambda k: fundpanel._asof_wide(fin.dropna(subset=[k]), k, dates, codes)  # noqa: E731
    yoy, ttm, l2, eq = A("yoy"), A("ttm"), A("l2"), A("equity")
    pct = lambda x, u=U: x.where(u).rank(axis=1, pct=True)  # noqa: E731
    js = ((1 - pct(vol20)) + (1 - pct(roll(turn, 20).mean())) + pct(eq / tmv)).where(U).rank(axis=1, pct=True).values > 0.9
    blue = (fmv.values >= 5e10) | np.isin(im.values, ["银行", "煤炭", "公用事业", "交通运输", "石油石化"])[None]
    hot = pd.DataFrame(zt).rolling(5, min_periods=1).max().values.astype(bool) | pd.DataFrame(dt).rolling(20, min_periods=1).max().values.astype(bool)
    for x in (vol20, roll(r, 20).max(), roll(turn, 20).mean()):
        hot |= (pct(x) > 0.8).values
    lossy = (l2 > 0).values | ~(ttm > 0).values
    score = pct(yoy / tmv).fillna(.5) + (1 - pct(r20)).fillna(.5) + (1 - pct(F / F.shift(60) - 1)).fillna(.5)
    ul = fundpanel._read("unlock")
    ul = ul[ul.code.isin(set(codes))].copy()
    ul["ratio"] = ul.shares / ul.code.map(sh.float_shares)
    UL = np.zeros((n, m), np.float32)
    pos = {x: i for i, x in enumerate(codes)}
    for q in ul.itertuples(index=False):
        i = dates.searchsorted(q.date)
        if i < n and np.isfinite(q.ratio):
            UL[i, pos[q.code]] += q.ratio
    f32 = lambda x: x.values.astype(np.float32)  # noqa: E731
    pd.to_pickle(dict(fx={k: f32(x) for k, x in fx.items()}, U=U, Ucnt=Ucnt, O=f32(o), H=f32(h), L=f32(l), C=f32(F), PC=f32(pc), r=f32(r), T=(c.notna() & (v > 0)).values,
                      V=f32(v), LIM=LIM.astype(np.float32), dt=dt, zt=zt, ndt=ndt, mk=mk.values, js=js, blue=blue, hot=hot, lossy=lossy,
                      score=f32(score), UL=UL, ind=im.values, dates=dates, codes=codes, yoyup=(yoy > 0).values, streak=streak), CACHE)
    print(f"缓存完成 {time.time() - t0:.0f}s  平均股票池 {U[200:].sum(1).mean():.0f}")


def load():
    K = pd.read_pickle(CACHE)
    K["s0"], K["sp"] = (int(K["dates"].searchsorted(pd.Timestamp(x))) for x in ("2017-01-01", "2023-01-01"))
    n = len(K["dates"])
    up = K["O"][1:] < K["C"][:-1] * (1 + K["LIM"][1:] - .003)
    K["can"] = np.vstack([K["T"][1:] & up, np.zeros((1, up.shape[1]), bool)])       # 信号日 t：t+1 开盘能不能买
    K["fw"] = {}
    for h in HS:
        y = np.full_like(K["C"], np.nan)
        y[: n - h] = K["C"][h:] / K["O"][1: n - h + 1] - 1
        K["fw"][h] = y
    return K


def tv(d, h):
    """按 h 天一块取平均后算 t，避免重叠高估。"""
    d = d[np.isfinite(d)]
    k = max(h, 5)
    if len(d) < 6 * k:
        return np.nan
    b = d[: len(d) // k * k].reshape(-1, k).mean(1)
    return b.mean() / b.std(ddof=1) * len(b) ** .5


def _factor(name):
    K = G
    x, U = K["fx"][name], K["U"] & K["can"]
    n = len(x)
    out = {h: np.full((n, 4), np.nan) for h in HS}
    for t in range(K["s0"], n - 2):
        j = np.flatnonzero(U[t] & np.isfinite(x[t]))
        if len(j) < 200:
            continue
        a = x[t, j]
        rk = np.argsort(np.argsort(a, kind="stable"), kind="stable") / len(j)
        for h in HS:
            if t + h >= n:
                continue
            y = K["fw"][h][t, j]
            m = y.mean()
            ry = np.argsort(np.argsort(y))
            out[h][t] = np.corrcoef(rk, ry)[0, 1], y[rk >= .95].mean() - m, y[rk < .05].mean() - m, m
    return name, out


def factor():
    t0 = time.time()
    G.update(load())
    with mp.get_context("fork").Pool(4) as p:
        R = dict(p.imap_unordered(_factor, list(G["fx"])))
    s0, sp = G["s0"], G["sp"]
    rows = []
    for k, o in R.items():
        for h in HS:
            z = o[h]
            a, b = z[s0:sp], z[sp:]
            hi = np.nanmean(a[:, 1]) > np.nanmean(a[:, 2])             # 方向只看训练期
            q = 1 if hi else 2
            rows.append((k, h, "大" if hi else "小", np.nanmean(a[:, 0]), np.nanmean(b[:, 0]), np.nanmean(a[:, q]), tv(a[:, q], h), np.nanmean(b[:, q]), tv(b[:, q], h),
                         np.nanmean(a[:, q] + a[:, 3]) - COST, np.nanmean(b[:, q] + b[:, 3]) - COST, np.nanmean(a[:, 3 - q]), np.nanmean(b[:, 3 - q])))
    D = pd.DataFrame(rows, columns="因子 持有 买 训IC 验IC 训超额 训t 验超额 验t 训净 验净 反向训 反向验".split())
    D.to_pickle(CACHE.with_name("short_factor.pkl"))
    print(f"{len(R)} 个因子 × {len(HS)} 种持有，{time.time() - t0:.0f}s。买排名最前 5%；超额 = 比股票池平均多赚（未扣成本），净 = 扣 0.3% 后的绝对收益；反向 = 另一头 5% 的超额")
    for h in HS:
        print(f"\n### 持有到第 {h} 天")
        for q in D[D.持有 == h].sort_values("训t", ascending=False).itertuples():
            print(f"{q.因子} 买{q.买} | IC {q.训IC:+.3f}/{q.验IC:+.3f} | 超额 {pq(q.训超额)} t{q.训t:.1f} / {pq(q.验超额)} t{q.验t:.1f} | 净 {pq(q.训净)} / {pq(q.验净)} | 反向 {pq(q.反向训)} / {pq(q.反向验)}")


def event():
    K = load()
    r, C, O, H, L, PC, V, U, LIM = (K[k] for k in ("r", "C", "O", "H", "L", "PC", "V", "U", "LIM"))
    s0, sp, n = K["s0"], K["sp"], len(C)
    lag = lambda x, k=1: np.vstack([np.full((k, x.shape[1]), 0 if x.dtype == bool else np.nan, x.dtype), x[:-k]])  # noqa: E731
    v5 = K["fx"]["今日量/5日均量"]
    r5, d250 = K["fx"]["5日涨幅"], K["fx"]["离250日高点"]
    lowv = pd.DataFrame(np.where(U, K["fx"]["特质波动(20日)"], np.nan)).rank(axis=1, pct=True).values < .3
    dt, zt, dn = K["dt"], K["zt"], PC * (1 - LIM + .003)
    good = K["yoyup"] & ~K["lossy"]
    yz = dt & (H <= L * 1.0001)
    zt35 = (lag(zt, 3) | lag(zt, 4) | lag(zt, 5)) & ~zt & ~lag(zt, 1) & ~lag(zt, 2)
    ind5, ind1 = K["fx"]["行业5日涨幅"], K["fx"]["行业今日涨幅"]
    E = {"连跌 ≥5 天": K["streak"] >= 5, "连跌 ≥8 天": K["streak"] >= 8, "连跌 ≥5 天 + 业绩好": (K["streak"] >= 5) & good,
         "低开 ≥5% 后收阳": (O / PC <= .95) & (C > O), "盘中跌停又打开(收盘比跌停高 3%)": (L <= dn) & (C > dn * 1.03),
         "今天收跌停": dt, "一字跌停打开": lag(yz) & ~yz, "跌停 + 业绩好": dt & good,
         "放量大阴(跌 ≥7%，量 ≥2 倍)": (r <= -.07) & (v5 >= 2), "放量大阴 + 业绩好": (r <= -.07) & (v5 >= 2) & good,
         "长下影 ≥5%": K["fx"]["今日下影线"] >= .05, "反包(昨跌 ≥5%，今收过昨开)": (lag(r) <= -.05) & (C > lag(O)),
         "涨停后第 3~5 天缩量回调": zt35 & (r < 0) & (v5 < .8), "低波动股急跌 ≥5%": lowv & (r <= -.05), "低波动股急跌 ≥5% + 业绩好": lowv & (r <= -.05) & good,
         "5 日跌 ≥15% + 业绩好": (r5 <= -.15) & good, "创 250 日新高 + 低波动": (d250 >= -.001) & lowv,
         "创 250 日新高 + 业绩好 + 低波动": (d250 >= -.001) & lowv & good, "大额解禁当天(≥10%)": K["UL"] >= .1,
         "大额解禁后第 5 天": lag(K["UL"], 5) >= .1, "行业单日跌 ≥4% + 业绩好": (ind1 <= -.04) & good, "行业 5 日跌 ≥10% + 业绩好": (ind5 <= -.10) & good}
    calm = np.ones(n, bool)
    for t in np.flatnonzero(K["ndt"] >= 50):
        calm[t] = False
    base = {h: np.array([np.nanmean(K["fw"][h][t, U[t] & K["can"][t]]) if (U[t] & K["can"][t]).any() else np.nan for t in range(n)]) for h in HS}
    print("只看非恐慌日（跌停 < 50 家）。每笔净 = 扣 0.3% 后平均；超额 = 按天平均比股票池多赚。训练 / 验证")
    for k, M in E.items():
        M = M & U & K["can"] & calm[:, None]
        o = []
        for h in HS:
            cell = []
            for a, b in ((s0, sp), (sp, n)):
                t, j = np.nonzero(M[a:b])
                y = K["fw"][h][t + a, j]
                q = np.isfinite(y)
                t, y = t[q] + a, y[q]
                d = pd.Series(y).groupby(t).mean()
                ex = d.values - base[h][d.index]
                cell.append((len(y), y.mean() - COST, (y > COST).mean(), ex.mean(), ex.mean() / ex.std(ddof=1) * len(ex) ** .5 / max(h / 3, 1) ** .5))
            a, b = cell
            o.append(f"{h}天 净{pq(a[1])}/{pq(b[1])} 胜{a[2]:.0%}/{b[2]:.0%} 超额{pq(a[3])}(t{a[4]:.1f})/{pq(b[3])}(t{b[4]:.1f})")
        print(f"{k} [{cell[0][0]}+{cell[1][0]}笔]\n   " + "\n   ".join(o))


def timing():
    K = load()
    U, Uc, C, mk, dates = K["U"], K["Ucnt"], pd.DataFrame(K["C"]), K["mk"], K["dates"]
    s0, sp, n = K["s0"], K["sp"], len(mk)
    sc = np.where(U & ~K["js"] & ~K["blue"] & ~K["hot"] & ~K["lossy"] & K["can"], K["score"], -np.inf)
    top = [np.argpartition(-x, 20)[:20][np.isfinite(x[np.argpartition(-x, 20)[:20]])] for x in sc]
    cnt = Uc.sum(1).clip(1)
    above = ((C > C.rolling(20).mean()).values & Uc).sum(1) / cnt
    low60 = ((C <= C.rolling(60).min() * 1.0001).values & Uc).sum(1) / cnt
    lm = pd.Series(np.log1p(np.nan_to_num(mk)))
    m5, m20 = lm.rolling(5).sum().values, lm.rolling(20).sum().values
    zp = np.array([np.nanmean(K["r"][t][K["zt"][t - 1] & Uc[t - 1]]) if t and (K["zt"][t - 1] & Uc[t - 1]).sum() > 4 else np.nan for t in range(n)])
    tot = pd.Series(np.nansum(np.where(Uc, K["fx"]["今日成交额"], 0), 1))
    shrink = (tot.rolling(5).mean() / tot.rolling(60).mean()).values
    nd = K["ndt"]
    panic = nd >= 50
    near = pd.Series(panic.astype(float)).rolling(11, min_periods=1).max().values > 0       # 10 天内有过恐慌信号
    S = {"跌停 ≥50 家（现用）": panic, "跌停 30~49 家": (nd >= 30) & (nd < 50), "站上 20 日线的股票 ≤10%": above <= .10, "站上 20 日线的股票 ≤15%": above <= .15,
         "站上 20 日线的股票 ≤20%": above <= .20, "创 60 日新低的股票 ≥20%": low60 >= .20, "创 60 日新低的股票 ≥30%": low60 >= .30,
         "全市场 5 日跌 ≥5%": m5 <= -.05, "全市场 5 日跌 ≥7%": m5 <= -.07, "全市场 20 日跌 ≥10%": m20 <= -.10, "全市场单日跌 ≥2%": mk <= -.02, "全市场单日跌 ≥3%": mk <= -.03,
         "昨日涨停股今天平均跌 ≥2%": zp <= -.02, "极度缩量(5/60 日 ≤0.65)": shrink <= .65,
         "5 日跌 ≥5% 后当天涨 ≥1.5%(确认反弹)": (np.r_[np.nan, m5[:-1]] <= -.05) & (mk >= .015), "上涨家数很多(全市场单日涨 ≥3%)": mk >= .03}

    def eps(sig, h, block=None):
        o, nx = [], s0
        for t in np.flatnonzero(sig):
            if t >= nx and t + h < n and len(top[t]) >= 15 and not (block is not None and block[t]):
                o.append(t)
                nx = t + h
        return np.array(o, int)
    fw = K["fw"]
    allp = {h: np.array([np.nanmean(fw[h][t, U[t] & K["can"][t]]) - COST if t + h < n else np.nan for t in range(n)]) for h in (5, 10)}
    sel = {h: np.array([np.nanmean(fw[h][t, top[t]]) - COST if t + h < n and len(top[t]) >= 15 else np.nan for t in range(n)]) for h in (5, 10)}
    for h in (5, 10):
        print(f"\n### 拿 {h} 天；平时每天买：选股 {pq(np.nanmean(sel[h][s0:sp]))} / {pq(np.nanmean(sel[h][sp:]))}，整池 {pq(np.nanmean(allp[h][s0:sp]))} / {pq(np.nanmean(allp[h][sp:]))}")
        print("时机 | 次数 | 用独立思考的选股：平均、胜率、t | 整池平均 || 只算离恐慌信号 10 天以外的")
        for k, g in S.items():
            o = []
            for bl in (None, near):
                e = eps(g, h, bl)
                a, b = e[e < sp], e[e >= sp]
                f = lambda q: f"{pq(sel[h][q].mean())} 胜{(sel[h][q] > 0).mean():.0%} t{sel[h][q].mean() / sel[h][q].std(ddof=1) * len(q) ** .5:.1f}" if len(q) > 4 else "少"  # noqa: E731
                o.append(f"{len(a)}+{len(b)}次 选股 {f(a)} / {f(b)}" + (f" 整池 {pq(allp[h][a].mean())}/{pq(allp[h][b].mean())}" if len(a) and len(b) else ""))
                if k.startswith("跌停 ≥50"):
                    break
            print(k, "|", " || ".join(o))
    # ---- 日历（全市场等权，收盘到收盘；隔夜 / 日内分开）
    print("\n### 日历（全市场等权每天平均，不扣成本）训练 / 验证")
    on = np.array([np.nanmean((K["O"][t] / K["PC"][t] - 1)[Uc[t]]) if Uc[t].any() else np.nan for t in range(n)])
    intr = np.array([np.nanmean((K["C"][t] / K["O"][t] - 1)[Uc[t] & K["T"][t]]) if Uc[t].any() else np.nan for t in range(n)])
    i = np.arange(n)
    tr, va = (i >= s0) & (i < sp), i >= sp
    gap_n = np.r_[(dates[1:] - dates[:-1]).days, 1]
    ym = dates.to_period("M")
    pos = pd.Series(1, index=i).groupby(ym).cumsum().values
    rev = pd.Series(1, index=i)[::-1].groupby(ym[::-1]).cumsum()[::-1].values
    hol = np.flatnonzero(gap_n >= 5)
    pre, post = np.zeros(n, bool), np.zeros(n, bool)
    for x in hol:
        pre[max(x - 4, 0): x + 1] = True
        post[x + 1: x + 6] = True
    cal = {f"周{'一二三四五'[d]}": dates.weekday == d for d in range(5)}
    cal |= {"月初前 3 天": pos <= 3, "月末后 3 天": rev <= 3, "长假前 5 天": pre, "长假后 5 天": post}
    cal |= {f"{m} 月": dates.month == m for m in range(1, 13)}
    for k, g in cal.items():
        o = []
        for w in (tr, va):
            x = mk[g & w]
            o.append(f"{pq(np.nanmean(x))} t{np.nanmean(x) / np.nanstd(x) * len(x) ** .5:.1f}（隔夜{pq(np.nanmean(on[g & w]))} 日内{pq(np.nanmean(intr[g & w]))}）")
        print(k, "|", " / ".join(o))


def merge():
    import yaml
    sys.path.insert(0, str(ROOT / "scripts"))
    import panic as pn
    from anchor_vs_js import stats
    K = load()
    s0, sp, n = K["s0"], K["sp"], len(K["mk"])
    sd = K["dates"][s0:]
    m5 = pd.Series(np.log1p(np.nan_to_num(K["mk"]))).rolling(5).sum().values
    A = K["ndt"] >= 50
    sc = np.where(K["U"] & ~K["js"] & ~K["blue"] & ~K["hot"] & ~K["lossy"], K["score"], -np.inf)
    order = np.argsort(-sc, axis=1, kind="stable")[:, :20]
    top = np.zeros_like(K["U"])
    live = np.zeros_like(K["U"])
    for t in range(s0, n):
        j = order[t][np.isfinite(sc[t, order[t]])]
        top[t, j] = True
        f = list(pd.Series(j).groupby(K["ind"][j], sort=False).first())
        live[t, (f + [x for x in j if x not in f])[:5]] = True
    bc = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["backtest"]
    pn.G.update(O=K["O"], C=K["C"], H=K["H"], L=K["L"], T=K["T"] & np.isfinite(K["O"]), LIM=K["LIM"], pools={"top": top, "live": live}, s0=s0, bc=bc)
    S = {"跌停 ≥50（现用）": A, "5 日跌 ≥5%": m5 <= -.05, "两者任一": A | (m5 <= -.05), "两者同时": A & (m5 <= -.05), "两者任一（5 日跌 ≥4%）": A | (m5 <= -.04),
         "两者任一（5 日跌 ≥6%）": A | (m5 <= -.06), "两者任一（5 日跌 ≥7%）": A | (m5 <= -.07)}
    print("5 只小账户：随机挑 = 前 20 名随机 5 只 100 次中位；网页挑法 = 每行业一只取前 5（一条路径）")
    for h in (5, 10):
        for k, sig in S.items():
            pn.G["sig"] = sig
            with mp.get_context("fork").Pool(4) as p:
                rs = p.map(pn.account, [("top", h, None, None, "one", i) for i in range(100)] + [("live", h, None, None, "one", 0)], chunksize=10)
            q = pd.DataFrame([stats(pd.Series(x[0], index=sd)) for x in rs])
            a, b = q.iloc[:100].median(), q.iloc[100]
            e = pn.ep_dates(sig, s0, n, h)
            x = np.array([(t, z) for r in rs[:100] for t, z in r[1]])
            w = x[:, 1] > 0
            print(f"拿 {h} 天 {k} | {sum(t < sp for t in e)}+{sum(t >= sp for t in e)}次 | 随机挑 训{pq(a.train, 1)} 验{pq(a.valid, 1)} 全{pq(a.cagr, 1)} 回撤{pq(a.mdd, 1)} 夏普{a.sharpe:.2f} 胜{w[x[:, 0] < sp].mean():.0%}/{w[x[:, 0] >= sp].mean():.0%}"
                  f" | 网页挑法 训{pq(b.train, 1)} 验{pq(b.valid, 1)} 全{pq(b.cagr, 1)} 回撤{pq(b.mdd, 1)}")
    # 随机对照：每年同样多的随机日子
    y10 = np.array([np.nanmean(K["fw"][10][t, top[t] & K["can"][t]]) - COST if t + 10 < n else np.nan for t in range(n)])
    rng, yr = np.random.default_rng(5), K["dates"].year.values
    allt = np.arange(s0, n - 11)
    for k in ("跌停 ≥50（现用）", "两者任一"):
        e = np.array(pn.ep_dates(S[k], s0, n, 10))
        cnt = pd.Series(yr[e]).value_counts()
        R = []
        for _ in range(2000):
            z = np.concatenate([rng.choice(allt[yr[allt] == y], c, replace=False) for y, c in cnt.items()])
            R.append((np.nanmean(y10[z[z < sp]]), np.nanmean(y10[z[z >= sp]])))
        R = np.array(R)
        a, b = y10[e[e < sp]], y10[e[e >= sp]]
        print(f"{k} 整篮子每次 {pq(a.mean())} / {pq(b.mean())}，去掉最好一次 {pq(np.sort(a)[:-1].mean())} / {pq(np.sort(b)[:-1].mean())}，最差 {pq(min(a.min(), b.min()))}；好过随机日子 {(R[:, 0] < a.mean()).mean():.0%} / {(R[:, 1] < b.mean()).mean():.0%}")
    # 恐慌日里，在现有打分上再加一个短线因子有没有用
    e = np.array(pn.ep_dates(S["两者任一"], s0, n, 10))
    tr = e < sp
    base = y10[e]
    print(f"\n恐慌日（任一信号，{tr.sum()}+{(~tr).sum()} 次）在现有打分上加一个因子（权重和其他三项一样），前 20 名每次平均的变化")
    ok = np.isfinite(sc) & K["can"]
    out = []
    for k, x in K["fx"].items():
        for sg in (1, -1):
            d = []
            for t in e:
                j = np.flatnonzero(ok[t])
                r = pd.Series(sg * x[t, j]).rank(pct=True).fillna(.5).values
                d.append(np.nanmean(K["fw"][10][t, j[np.argsort(-(sc[t, j] + r), kind="stable")[:20]]]) - COST)
            d = np.array(d) - base
            out.append((k, "大" if sg > 0 else "小", d[tr].mean(), d[tr].mean() / d[tr].std(ddof=1) * tr.sum() ** .5, d[~tr].mean(), d[~tr].mean() / d[~tr].std(ddof=1) * (~tr).sum() ** .5))
    out.sort(key=lambda z: -z[3])
    for q in out[:12]:
        print(f"加 {q[0]}（{q[1]}） | {pq(q[2])} t{q[3]:.1f} / {pq(q[4])} t{q[5]:.1f}")
    print("两段都变好的：", sum(q[2] > 0 and q[4] > 0 for q in out), "/", len(out))


if __name__ == "__main__":
    {"prep": prep, "factor": factor, "event": event, "timing": timing, "merge": merge}[sys.argv[1]]()
