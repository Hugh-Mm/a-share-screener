"""独立于净水回踩的新选股标准：单指标检验 → 排列组合 → 逐年滚动挑选 → 小账户。

    python scripts/combo_search.py prep      # 建缓存（约 1.5 分钟）
    python scripts/combo_search.py single    # 单个指标、单个排雷条件
    python scripts/combo_search.py search    # 排列组合 + 逐年滚动挑选
    python scripts/combo_search.py panic     # 恐慌日里用同样的指标选股
    python scripts/combo_search.py final     # 稳健组合放进 5 / 10 / 20 只小账户
缓存放在环境变量 COMBO_CACHE 指定的目录（默认系统临时目录），不进仓库。
股票池：上市满 120 天、20 日均成交额 ≥ 3000 万、流通市值 ≥ 20 亿、不含创业板 / ST，
        不含净水回踩的因子池（低波动 + 低换手 + 低 PB 前 10%）。
每 5 个交易日看一次收盘数据，第二天开盘成交。
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
CACHE = Path(os.environ.get("COMBO_CACHE", tempfile.gettempdir())) / "combo_cache.pkl"
STEP = 5
np.seterr(all="ignore")

# 名称 -> 方向（+1 越大越好，-1 越小越好）。方向按常识 / 以前的检验先定好，不在这里调
DIR = {"5日涨幅": -1, "20日涨幅": -1, "60日涨幅": -1, "行业内20日涨幅": -1, "离20日线": -1, "日RSI": -1,
       "20日波动": -1, "20日最大涨幅": -1, "20日换手": -1, "换手突增(5/60日)": -1, "量价相关(20日)": -1,
       "隔夜涨幅(20日)": -1, "日内涨幅(20日)": -1, "上影线(20日)": -1, "成交额": -1, "流通市值": -1, "冷清度(波动/成交额)": 1,
       "低PB": 1, "低PE": 1, "扣非改善": 1, "营收增长": 1, "ROE": 1, "毛估现金流代理(扣非/净利)": 1,
       "股东户数变化": -1, "行业20日强度": 1}


def prep():
    import small_account as sa
    from screener import fundpanel, sources, store
    from screener import indicators as ind
    t0 = time.time()
    D, w, res, cfg = sa.prepare(extra=True)
    dates, codes = D["dates"], list(w["close"].columns)
    n, m = D["C"].shape
    c, o, h, l, v = (w[k] for k in ("close", "open", "high", "low", "volume"))
    F = c.ffill()
    pc = ind.prev_valid(c)
    r = c / pc - 1
    nm = store.read_meta("universe").set_index("code")["name"].reindex(codes).fillna("")
    st = (nm.str.upper().str.contains("ST") | nm.str.contains("退")).values
    cy = np.array([x[2:5] in ("300", "301", "302") for x in codes])
    LIM = np.broadcast_to(np.array([sources.limit_pct(x, "") for x in codes]), (n, m)).copy()
    LIM[np.ix_(dates < pd.Timestamp("2020-08-24"), cy)] = 0.10
    fac = store.read_meta("factors").set_index("code")["factor"].reindex(codes).values
    qfq = c / fac
    sh = store.read_meta("shares").set_index("code").reindex(codes)
    fmv, tmv = qfq.ffill() * sh.float_shares.values, qfq.ffill() * sh.total_shares.values
    val = v * 100 * qfq
    amt = val.rolling(20, min_periods=10).mean()
    turn = val / fmv
    Uall = ((c.notna().cumsum() > 120) & c.notna() & (amt >= 3e7) & (fmv >= 2e9)).values
    U0 = Uall & ~st[None]
    im = store.read_meta("industry").drop_duplicates("code").set_index("code").reindex(codes).fillna("?")
    fin = fundpanel._read("fin_q").sort_values(["code", "period"]).copy()
    fin["avail"] = fin.period.map(fundpanel.avail_date)
    g = fin.groupby("code")
    fin["ttm"] = g.np_q.rolling(4).sum().values
    fin["dttm"] = g.dedt_q.rolling(4).sum().values
    fin["yoy"] = fin.dedt_q - g.dedt_q.shift(4)
    fin["ry"] = fin.rev_q / g.rev_q.shift(4) - 1
    A = lambda k: fundpanel._asof_wide(fin.dropna(subset=[k]), k, dates, codes)  # noqa: E731
    ttm, dttm, yoy, ry, eq = A("ttm"), A("dttm"), A("yoy"), A("ry"), A("equity")
    hd = fundpanel._read("holders").sort_values(["code", "date"]).copy()
    hd = hd[hd.date.dt.is_quarter_end]
    hd["chg"] = hd.holders / hd.groupby("code").holders.shift(1) - 1
    hd["avail"] = hd.date.map(fundpanel.avail_date)
    hchg = fundpanel._asof_wide(hd.dropna(subset=["chg"]), "chg", dates, codes)
    print(f"基础 {time.time() - t0:.0f}s", flush=True)
    r20 = F / F.shift(20) - 1
    rm = r20.where(U0)
    imean = rm.T.groupby(im.industry.values).transform("mean").T
    on, intr = np.log(o / pc), np.log(c / o)
    x, y = r.where(v > 0), turn.where(v > 0)          # 量价相关：收盘价与换手率的 20 日相关
    p = c
    mp_, my = p.rolling(20, min_periods=15).mean(), y.rolling(20, min_periods=15).mean()
    cov = (p * y).rolling(20, min_periods=15).mean() - mp_ * my
    corr = cov / (p.rolling(20, min_periods=15).std(ddof=0) * y.rolling(20, min_periods=15).std(ddof=0))
    up = (h - np.maximum(o, c)) / pc
    vol20 = r.rolling(20, min_periods=15).std()
    fx = {"5日涨幅": F / F.shift(5) - 1, "20日涨幅": r20, "60日涨幅": F / F.shift(60) - 1, "行业内20日涨幅": r20 - imean,
          "离20日线": F / F.rolling(20, min_periods=15).mean() - 1, "日RSI": res["rsi"], "20日波动": vol20,
          "20日最大涨幅": r.rolling(20, min_periods=15).max(), "20日换手": turn.rolling(20, min_periods=10).mean(),
          "换手突增(5/60日)": turn.rolling(5, min_periods=3).mean() / turn.rolling(60, min_periods=30).mean(),
          "量价相关(20日)": corr, "隔夜涨幅(20日)": on.rolling(20, min_periods=15).sum(),
          "日内涨幅(20日)": intr.rolling(20, min_periods=15).sum(), "上影线(20日)": up.rolling(20, min_periods=15).mean(),
          "成交额": amt, "流通市值": fmv, "冷清度(波动/成交额)": (r.abs() / val).rolling(20, min_periods=10).mean(),
          "低PB": eq / tmv, "低PE": ttm / tmv, "扣非改善": yoy / tmv, "营收增长": ry, "ROE": dttm / eq.where(eq > 0),
          "毛估现金流代理(扣非/净利)": (dttm / ttm).where(ttm > 0).clip(-1, 2), "股东户数变化": hchg, "行业20日强度": imean}
    ztm = (r >= LIM - 0.003).astype(float)
    dtm = (r <= -LIM + 0.003).astype(float)
    s0 = int(dates.searchsorted(pd.Timestamp("2017-01-01")))
    # 恐慌日（和 scripts/panic.py 一致）：跌停 ≥ 50 家，10 个交易日内只算一次
    Up = ((c.notna().cumsum() > 120) & c.notna() & ~st & (amt >= 3e7) & (fmv >= 1e9)).values
    ndt = (np.vstack([Up[:1] & False, Up[:-1]]) & (r.values <= -LIM + 0.003)).sum(1)
    ev, nxt = [], s0
    for t in np.flatnonzero(ndt >= 50):
        if t >= nxt and t + 10 < n:
            ev.append(t)
            nxt = t + 10

    def pack(T, path):
        pct = lambda z: z.where(U0).rank(axis=1, pct=True)  # noqa: E731
        pk = {k: pct(fx[k]).values[T] for k in ("20日波动", "20日最大涨幅", "60日涨幅", "20日换手", "成交额")}
        ls, gw = D["fund"]["loss_streak"].values[T], D["fund"]["gw_ratio"].values[T]
        mines = {"连亏≥2季": ls >= 2, "近4季亏损": ~(ttm.values[T] > 0), "商誉>30%": gw > 0.3,
                 "营收<3亿": A("rev_q").values[T] * 4 < 3e8, "解禁≥10%": D["fund"]["unlock_bad"].fillna(False).values[T].astype(bool),
                 "近5天涨停": ztm.rolling(5, min_periods=1).max().values[T] > 0,
                 "近20天跌停": dtm.rolling(20, min_periods=1).max().values[T] > 0,
                 "波动最高20%": pk["20日波动"] > 0.8, "单日暴涨最高20%": pk["20日最大涨幅"] > 0.8,
                 "60日涨幅最高20%": pk["60日涨幅"] > 0.8, "换手最高20%": pk["20日换手"] > 0.8, "成交额最高20%": pk["成交额"] > 0.8,
                 "创250日新低": (F <= F.rolling(250, min_periods=120).min() * 1.001).values[T],
                 "股东户数增>20%": hchg.values[T] > 0.2, "扣非同比恶化": yoy.values[T] < 0, "RSI>75": res["rsi"].values[T] > 75}
        keep = ~cy
        js = D["pool"][T]
        U = U0[T] & ~js & keep[None]
        X = {}
        for k, z in fx.items():
            a = z.values[T].astype(np.float64) if isinstance(z, pd.DataFrame) else z[T]
            rk = pd.DataFrame(np.where(U, a, np.nan)).rank(axis=1, pct=True).values
            rk = rk if DIR[k] > 0 else 1 - rk
            X[k] = np.where(np.isfinite(rk), rk, np.where(U, 0.5, np.nan)).astype(np.float32)
        O, C = D["O"], D["C"]
        T1 = T + 1
        trade = np.isfinite(O[T1])
        canbuy = trade & (O[T1] < C[T] * (1 + LIM[T1] - 0.003))
        # 持有价值：开盘价；停牌用前收
        P = np.where(trade, O[T1], C[T])
        pd.to_pickle(dict(X=X, U=U, U0=U0[T] & keep[None], Ust=Uall[T] & keep[None] & ~js, js=js, mines=mines, P=P, canbuy=canbuy, T=T,
                          dates=dates, codes=codes, fmv=(fmv / 1e8).values[T].astype(np.float32), ind=im.industry.values,
                          eqO=O.astype(np.float32), C=C.astype(np.float32), H=D["H"].astype(np.float32), LIM=LIM.astype(np.float32),
                          L=l.values.astype(np.float32), idx=D["idx"], raw={k: (z.values if isinstance(z, pd.DataFrame) else z)[T].astype(np.float32) for k, z in fx.items()}), path)
        print(f"缓存 {path}  {time.time() - t0:.0f}s  样本日 {len(T)}  平均股票 {U.sum(1).mean():.0f}")

    pack(np.arange(s0, n - 1, STEP), CACHE)
    pack(np.array(ev), CACHE.with_name("combo_panic.pkl"))


def f2(x):
    return f"{x * 100:+.2f}%"


def tval(d):
    d = d[np.isfinite(d)]
    b = d[: len(d) // 4 * 4].reshape(-1, 4).mean(1)          # 4 期一块，减轻重叠
    return b.mean() / b.std(ddof=1) * len(b) ** 0.5


def single():
    K = pd.read_pickle(CACHE)
    U, P, cb, T, dates = K["U"], K["P"], K["canbuy"], K["T"], K["dates"]
    yr = dates[T].year.values
    print("指标 | 最好10%每期超额(持有5天/20天) 训练 t ; 验证 t | IC(20天) 训/验 | 正超额年份")
    for k in K["X"]:
        x, out = K["X"][k], []
        ic, ex = [], {1: [], 4: []}
        for i in range(len(T)):
            for hh in (1, 4):
                if i + hh >= len(T):
                    ex[hh].append(np.nan)
                    if hh == 4:
                        ic.append(np.nan)
                    continue
                j = np.flatnonzero(U[i] & cb[i])
                y = P[i + hh, j] / P[i, j] - 1
                s = x[i, j]
                q = s > np.quantile(s, 0.9)
                ex[hh].append(y[q].mean() - y.mean() if q.sum() > 20 else np.nan)
                if hh == 4:
                    ic.append(np.corrcoef(s, pd.Series(y).rank().values)[0, 1])
        tr = yr < 2023
        for hh in (1, 4):
            d = np.array(ex[hh])
            out.append(f"{f2(np.nanmean(d[tr]))} t{tval(d[tr]):.1f} ; {f2(np.nanmean(d[~tr]))} t{tval(d[~tr]):.1f}")
        d4 = pd.Series(ex[4]).groupby(yr).mean()
        ic = np.array(ic)
        print(f"{k} | {out[0]} | {out[1]} | {np.nanmean(ic[tr]):+.3f}/{np.nanmean(ic[~tr]):+.3f} | {(d4 > 0).sum()}/{len(d4)}")
    print("\n排雷 | 命中占比 | 命中后20天比其余 训 t ; 验 t | 20天亏超20% 命中 vs 其余")
    for k, x in K["mines"].items():
        d, z = [], np.zeros(4)
        for i in range(len(T) - 4):
            j = np.flatnonzero(U[i] & cb[i])
            y, q = P[i + 4, j] / P[i, j] - 1, x[i, j]
            d.append(y[q].mean() - y[~q].mean() if q.sum() > 10 else np.nan)
            z += [(y[q] < -.2).sum(), q.sum(), (y[~q] < -.2).sum(), (~q).sum()]
        d = np.array(d)
        tr = yr[: len(d)] < 2023
        print(f"{k} | {(x & U).sum() / U.sum():.0%} | {f2(np.nanmean(d[tr]))} t{tval(d[tr]):.1f} ; {f2(np.nanmean(d[~tr]))} t{tval(d[~tr]):.1f} | {z[0] / z[1]:.1%} vs {z[2] / z[3]:.1%}")


# ---------- 排列组合
# 只放训练期（2017–2022）单独检验为正的指标；隔夜涨幅在训练期是反过来的（越高越好），所以翻转
FAC = ["量价相关(20日)", "日内涨幅(20日)", "隔夜高(20日)", "成交额", "20日换手", "20日涨幅", "行业内20日涨幅",
       "20日最大涨幅", "低PB", "扣非改善", "冷清度(波动/成交额)"]
MINE = {"不排雷": [], "基本面": ["连亏≥2季", "近4季亏损", "商誉>30%", "营收<3亿", "解禁≥10%"],
        "热度": ["近5天涨停", "近20天跌停", "波动最高20%", "单日暴涨最高20%", "换手最高20%"]}
MINE["基本面+热度"] = MINE["基本面"] + MINE["热度"]
HOLDS = {"5天": 1, "10天": 2, "20天": 4}
BLUE = {"含蓝筹": False, "去蓝筹": True}
K_SEL, COST = 20, 0.003
Z = {}


def load():
    K = pd.read_pickle(CACHE)
    K["X"]["隔夜高(20日)"] = 1 - K["X"]["隔夜涨幅(20日)"]
    K["blue"] = (K["fmv"] >= 500) | np.isin(K["ind"], ["银行", "煤炭", "公用事业", "交通运输", "石油石化"])[None]
    return K


def universe(K, mine, noblue, base="U"):
    u = K[base].copy()
    for k in MINE[mine]:
        u &= ~K["mines"][k]
    return u & ~K["blue"] if noblue else u


def walk(score, cb, R, h, off=0, k=K_SEL):
    """每 h 期调仓：持有的还在前 3k 名就留，空位按排名补。返回每 5 天的净收益和换手。"""
    nt = len(score)
    out, hold, to = np.zeros(nt - 1, np.float32), np.empty(0, int), 0.0
    for i in range(off, nt - 1):
        c = 0.0
        if (i - off) % h == 0:
            s = score[i]
            top = np.argpartition(-s, 3 * k)[:3 * k]
            top = top[np.argsort(-s[top], kind="stable")]
            top = top[np.isfinite(s[top])]
            stay = hold[np.isin(hold, top)]
            new = [j for j in top if cb[i, j] and j not in stay][: k - len(stay)]
            h2 = np.concatenate([stay, np.array(new, int)])
            c = len(new) / k * COST
            to += len(new) / k
            hold = h2
        out[i] = R[i, hold].sum() / k - c
    return out, to


def _job(a):
    combo, us = a
    x = sum(Z["X"][f] for f in combo)
    res = []
    for mine, bl in us:
        s = np.where(Z["UU"][(mine, bl)], x, -np.inf)
        s = np.where(np.isfinite(s), s, -np.inf)
        for hn, h in HOLDS.items():
            o, to = walk(s, Z["cb"], Z["R"], h)
            res.append((combo, mine, bl, hn, to, o))
    return res


def search():
    import itertools
    import multiprocessing as mp
    t0 = time.time()
    K = load()
    col = K["U"].any(0)
    P = K["P"][:, col]
    Z.update(X={f: K["X"][f][:, col] for f in FAC}, cb=K["canbuy"][:, col], R=np.nan_to_num(P[1:] / P[:-1] - 1).astype(np.float32),
             UU={(m, b): universe(K, m, BLUE[b])[:, col] for m in MINE for b in BLUE})
    us = list(Z["UU"])
    combos = [c for q in (1, 2, 3, 4) for c in itertools.combinations(FAC, q)]
    with mp.get_context("fork").Pool(4) as pool:
        rs = [x for r in pool.imap_unordered(_job, [(c, us) for c in combos], chunksize=4) for x in r]
    meta = pd.DataFrame([(" + ".join(r[0]), len(r[0]), r[1], r[2], r[3], r[4]) for r in rs], columns=["指标", "个数", "排雷", "蓝筹", "持有", "换手"])
    Y = np.stack([r[5] for r in rs])
    U, cb = K["U"][:, col], Z["cb"]
    bench = np.array([Z["R"][i][U[i] & cb[i]].mean() for i in range(len(P) - 1)])
    pd.to_pickle((meta, Y, bench, K["dates"][K["T"][:-1]]), CACHE.with_name("combo_res.pkl"))
    print(f"{len(meta)} 种组合  {time.time() - t0:.0f}s")
    report()


def report():
    meta, Y, b, dt = pd.read_pickle(CACHE.with_name("combo_res.pkl"))
    yr, py = dt.year.values, 244 / STEP
    ann = lambda a: np.exp(np.log1p(a).mean(-1) * py) - 1  # noqa: E731
    ir = lambda a: (a - b[None, sel]).mean(1) / (a - b[None, sel]).std(1) * py ** 0.5  # noqa: E731
    tr = yr < 2023
    q = lambda x: f"{x * 100:+.1f}%"  # noqa: E731
    dd = lambda a: (np.cumprod(1 + a) / np.maximum.accumulate(np.cumprod(1 + a)) - 1).min()  # noqa: E731
    M = meta.copy()
    M["训"], M["验"] = ann(Y[:, tr]), ann(Y[:, ~tr])
    sel = tr
    M["训IR"] = ir(Y[:, tr])
    sel = ~tr
    M["验IR"] = ir(Y[:, ~tr])
    print("股票池平均（不扣成本） 训", q(ann(b[tr])), "验", q(ann(b[~tr])), " 组合扣成本后 两段都赚钱", f"{((M.训 > 0) & (M.验 > 0)).mean():.0%}",
          "两段都跑赢股票池", f"{((M.训 > ann(b[tr])) & (M.验 > ann(b[~tr]))).mean():.0%}", " 训/验 IR 排名相关", round(M.训IR.rank().corr(M.验IR.rank()), 2))
    print("\n一、加入该项 相比 不加，平均年化差（训 / 验）")
    for f in FAC:
        h = M["指标"].str.split(" + ", regex=False).apply(lambda z: f in z)
        a = M[h & (M["个数"] > 1)]
        z = M[~h]
        print(f"{f}: {q(a.训.mean() - z.训.mean())} / {q(a.验.mean() - z.验.mean())}")
    for c in ("排雷", "蓝筹", "持有", "个数"):
        g = M.groupby(c)[["训", "验", "换手"]].mean()
        print(c, {k: (q(v.训), q(v.验), f"换手{v.换手 / 9.9:.0f}倍/年") for k, v in g.iterrows()})
    M["回撤"] = [dd(y) for y in Y]
    T = M.sort_values("训IR", ascending=False)
    print("\n二、按训练期挑的前 15 名，验证期表现")
    for i, t in T.head(15).iterrows():
        print(f"{t.指标} | {t.排雷} | {t.蓝筹} | {t.持有} | 训{q(t.训)} IR{t.训IR:.2f} | 验{q(t.验)} IR{t.验IR:.2f} | 回撤{q(t.回撤)}")
    for k in (10, 50, 200, 1000):
        print(f"训练前{k}: 验证年化均值 {q(T.head(k).验.mean())}，跑赢股票池的比例 {(T.head(k).验 > ann(b[~tr])).mean():.0%}")
    print("\n三、逐年滚动：每年只用以前的数据挑，下一年实际表现")
    allr = {k: [] for k in ("第1名", "前20名平均", "全部组合平均", "股票池")}
    for y in range(2020, 2027):
        sel = yr < y
        v = ir(Y[:, sel])
        o = np.argsort(-v)
        w = yr == y
        z = {"第1名": Y[o[0], w], "前20名平均": Y[o[:20]][:, w].mean(0), "全部组合平均": Y[:, w].mean(0), "股票池": b[w]}
        for k in z:
            allr[k].append(z[k])
        t = meta.loc[o[0]]
        print(y, {k: q(np.prod(1 + a) - 1) for k, a in z.items()}, "|", t.指标, t.排雷, t.蓝筹, t.持有)
    for k, a in allr.items():
        a = np.concatenate(a)
        print(k, "2020–2026 年化", q(ann(a)), "回撤", q(dd(a)), "夏普", round(a.mean() / a.std() * py ** .5, 2))


# ---------- 恐慌日选股：信号次日开盘买，第 10 天收盘卖
PF = FAC + ["5日涨幅", "60日涨幅", "流通市值"]


def panic():
    import itertools
    t0 = time.time()
    K = pd.read_pickle(CACHE.with_name("combo_panic.pkl"))
    K["X"]["隔夜高(20日)"] = 1 - K["X"]["隔夜涨幅(20日)"]
    K["blue"] = (K["fmv"] >= 500) | np.isin(K["ind"], ["银行", "煤炭", "公用事业", "交通运输", "石油石化"])[None]
    T, cb = K["T"], K["canbuy"]
    yr = K["dates"][T].year.values
    y = K["C"][T + 10] / K["P"] - 1 - COST
    UU = {(m, b): universe(K, m, BLUE[b]) & cb & np.isfinite(y) for m in MINE for b in BLUE}
    rows, Y, big = [], [], []
    for (m, b), u in UU.items():
        js = [np.flatnonzero(x) for x in u]
        rows.append(("（不排序，整池）", 0, m, b))
        Y.append([y[i, j].mean() for i, j in enumerate(js)])
        big.append([(y[i, j] < -.15).mean() for i, j in enumerate(js)])
        V = {f: [K["X"][f][i, j] for i, j in enumerate(js)] for f in PF}
        yy = [y[i, j] for i, j in enumerate(js)]
        for q in (1, 2, 3):
            for c in itertools.combinations(PF, q):
                o, g = [], []
                for i in range(len(T)):
                    s = sum(V[f][i] for f in c)
                    z = yy[i][np.argpartition(-s, 20)[:20]]
                    o.append(z.mean())
                    g.append((z < -.15).mean())
                rows.append((" + ".join(c), q, m, b))
                Y.append(o)
                big.append(g)
    M, Y, big = pd.DataFrame(rows, columns=["指标", "个数", "排雷", "蓝筹"]), np.array(Y), np.array(big)
    tr = yr < 2023
    q = lambda x: f"{x * 100:+.2f}%"  # noqa: E731
    M["训"], M["验"] = Y[:, tr].mean(1), Y[:, ~tr].mean(1)
    M["训t"], M["验t"] = (Y[:, w].mean(1) / Y[:, w].std(1, ddof=1) * w.sum() ** .5 for w in (tr, ~tr))
    M["胜训"], M["胜验"], M["大亏"] = (Y[:, tr] > 0).mean(1), (Y[:, ~tr] > 0).mean(1), big.mean(1)
    pd.to_pickle((M, Y, big, K["dates"][T]), CACHE.with_name("panic_res.pkl"))
    base = M[M["个数"] == 0]
    print(f"{len(M)} 种  {time.time() - t0:.0f}s  恐慌 {tr.sum()} + {(~tr).sum()} 次\n整池：")
    for _, t in base.iterrows():
        print(t.排雷, t.蓝筹, q(t.训), q(t.验), f"大亏{t.大亏:.1%}")
    S = M[M["个数"] > 0]
    b0 = base[(base.排雷 == "不排雷") & (base.蓝筹 == "含蓝筹")].iloc[0]
    print("两段都赚", f"{((S.训 > 0) & (S.验 > 0)).mean():.0%}", "两段都好于整池", f"{((S.训 > b0.训) & (S.验 > b0.验)).mean():.0%}", "训/验 排名相关", round(S.训.rank().corr(S.验.rank()), 2))
    for f in PF:
        h = S["指标"].str.split(" + ", regex=False).apply(lambda z: f in z)
        a, z = S[h & (S["个数"] > 1)], S[~h]
        print(f"{f}: {q(a.训.mean() - z.训.mean())} / {q(a.验.mean() - z.验.mean())}  大亏 {a.大亏.mean():.1%} vs {z.大亏.mean():.1%}")
    print(S.groupby("排雷")[["训", "验", "大亏"]].mean().round(4).to_string(), "\n", S.groupby("蓝筹")[["训", "验", "大亏"]].mean().round(4).to_string())
    B = S.sort_values("训t", ascending=False)
    for _, t in B.head(12).iterrows():
        print(f"{t.指标} | {t.排雷} | {t.蓝筹} | 训{q(t.训)} t{t.训t:.1f} 胜{t.胜训:.0%} | 验{q(t.验)} t{t.验t:.1f} 胜{t.胜验:.0%} | 大亏{t.大亏:.1%}")
    for k in (10, 50, 200):
        print(f"训练前{k}: 验证均值 {q(B.head(k).验.mean())}（整池 {q(b0.验)}）")
    wf = {k: [] for k in ("第1名", "前20名平均", "整池")}
    for a in range(2020, 2027):
        w, p_ = yr == a, yr < a
        o = np.argsort(-(Y[S.index][:, p_].mean(1) / Y[S.index][:, p_].std(1, ddof=1)))
        wf["第1名"] += list(Y[S.index][o[0], w])
        wf["前20名平均"] += list(Y[S.index][o[:20]][:, w].mean(0))
        wf["整池"] += list(Y[b0.name, w])
    for k, a in wf.items():
        a = np.array(a)
        print("滚动 2020–2026", k, f"{len(a)}次 平均{q(a.mean())} 胜{(a > 0).mean():.0%} 最差{q(a.min())}")


# ---------- 稳健组合：不挑冠军，用训练期单独检验 t>2 的 6 个指标等权
FINAL = {
    "六指标等权": (["量价相关(20日)", "日内涨幅(20日)", "隔夜高(20日)", "成交额", "20日换手", "扣非改善"], "基本面+热度", "去蓝筹"),
    "六指标等权·不排雷": (["量价相关(20日)", "日内涨幅(20日)", "隔夜高(20日)", "成交额", "20日换手", "扣非改善"], "不排雷", "去蓝筹"),
    "训练冠军": (["量价相关(20日)", "成交额", "扣非改善"], "不排雷", "去蓝筹"),
    "训练冠军·全排雷": (["量价相关(20日)", "成交额", "扣非改善"], "基本面+热度", "去蓝筹"),
    "两段都正的指标（事后）": (["成交额", "低PB", "冷清度(波动/成交额)"], "基本面", "去蓝筹"),
}


def final():
    K = load()
    P, cb = K["P"], K["canbuy"]
    R = np.nan_to_num(P[1:] / P[:-1] - 1).astype(np.float32)
    dt = K["dates"][K["T"][:-1]]
    yr = dt.year.values
    py = 244 / STEP
    ann = lambda a: np.exp(np.log1p(a).mean() * py) - 1  # noqa: E731
    dd = lambda a: (np.cumprod(1 + a) / np.maximum.accumulate(np.cumprod(1 + a)) - 1).min()  # noqa: E731
    q = lambda x: f"{x * 100:+.1f}%"  # noqa: E731
    ix = K["idx"][K["T"]]
    c1 = pd.read_parquet(ROOT / "data/meta/index_csi1000.parquet").set_index("date")["close"].astype(float)
    c1.index = pd.to_datetime(c1.index)
    c1 = c1.reindex(K["dates"]).ffill().values[K["T"]]
    for nme, z in (("沪深300/主指数", ix), ("中证1000", c1)):
        a = z[1:] / z[:-1] - 1
        print(nme, "训", q(ann(a[yr < 2023])), "验", q(ann(a[yr >= 2023])), "回撤", q(dd(a)), {y: q(np.prod(1 + a[yr == y]) - 1) for y in range(2023, 2027)})
    for lab, (fs, m, b) in FINAL.items():
        for base in ("U",):
            u = universe(K, m, BLUE[b], base)
            s = sum(np.nan_to_num(K["X"][f], nan=0.5) for f in fs)
            s = np.where(u, s, -np.inf)
            for k in (5, 10, 20):
                for hn, h in (("10天", 2), ("20天", 4)):
                    o = [walk(s, cb, R, h, off, k)[0][3:] for off in range(h)]
                    y3 = yr[3:]
                    A = [(ann(x[y3 < 2023]), ann(x[y3 >= 2023]), ann(x), dd(x)) for x in o]
                    print(f"{lab} | {k}只 {hn} | 训{q(np.mean([a[0] for a in A]))} 验{q(np.mean([a[1] for a in A]))} 全{q(np.mean([a[2] for a in A]))} 回撤{q(np.mean([a[3] for a in A]))}")


if __name__ == "__main__":
    {"prep": prep, "single": single, "search": search, "report": report, "panic": panic, "final": final}[sys.argv[1]]()
