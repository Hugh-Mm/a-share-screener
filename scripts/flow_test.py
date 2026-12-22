"""场外资金测试：ETF 申购赎回、融资余额、主力资金流，对大盘时机和选股有没有用。

数据由 scripts/fetch_flows.py 下载。运行顺序：
    python scripts/flow_test.py need      # 列出要下载价格的 ETF（再跑 fetch_flows.py price）
    python scripts/flow_test.py prep      # 合成市场级序列和个股矩阵
    python scripts/flow_test.py market    # 市场级：资金指标 → 之后大盘、恐慌日反弹
    python scripts/flow_test.py stock     # 个股级：主力资金、融资因子
    python scripts/flow_test.py overlay   # 加到静水回踩、独立思考上，收益有没有变化
可用时间：ETF 份额、融资余额第二天早上才公布，决策时只用前一天的；主力资金当天收盘后可用。
训练期 2017–2022，验证期 2023 至今。需要先跑 scripts/short_factors.py prep、scripts/js_opt.py prep。
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
BASE = Path(os.environ.get("COMBO_CACHE", tempfile.gettempdir()))
DIR = BASE / "flows"
np.seterr(all="ignore")
BROAD = re.compile(r"300|500|1000|2000|800|180|380|A50|A100|A500|上证50|50ETF|综指|综合|上证指|MSCI|科创50|科创100|科创200|科创板|双创|创业板|中证A|沪深|上证")
ABROAD = re.compile(r"恒生|港|H股|中概|纳指|纳斯达克|标普|日经|德国|法国|沙特|东南亚|亚太|美国|道琼斯|新兴|巴西|债|货币|现金|添益|日利|黄金|金ETF|豆粕|有色期")


def P(x, nd=2):
    return "-" if not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def etf_long():
    rows = []
    for f in sorted((DIR / "etf").glob("*.json")):
        for c, n, t, v in json.loads(f.read_text(encoding="utf-8")):
            rows.append((f.stem, c, n, t, v))
    d = pd.DataFrame(rows, columns=["date", "code", "name", "type", "vol"])
    d["date"] = pd.to_datetime(d["date"])
    nm = d.drop_duplicates("code", keep="last").set_index("code")["name"]
    ty = d.drop_duplicates("code", keep="last").set_index("code")["type"]
    eq = [c for c in nm.index if ty[c] in ("单市", "跨市", "单市场", "跨市场", "科创板") or (ty[c] not in ("跨境", "债券", "货币", "黄金", "商品", "现金") and not ABROAD.search(nm[c]))]
    eq = [c for c in eq if not ABROAD.search(nm[c]) and c[:3] not in ("511", "513", "518")]      # 债券 / 货币、跨境、黄金
    return d[d.code.isin(eq)], nm


def need():
    d, nm = etf_long()
    mx = d.groupby("code").vol.max().sort_values(ascending=False)
    big = mx[mx >= 50000]
    (DIR / "need_price.json").write_text(json.dumps(list(big.index)))
    last = d[d.date == d.date.max()]
    print(f"A 股股票 ETF {len(mx)} 只，份额到过 5 亿份的 {len(big)} 只，占现在总份额 {last[last.code.isin(big.index)].vol.sum() / last.vol.sum():.1%}")


def prep():
    t0 = time.time()
    K = pd.read_pickle(BASE / "short_cache.pkl")
    dates, codes = K["dates"], K["codes"]
    d, nm = etf_long()
    S = d.pivot_table(index="date", columns="code", values="vol").reindex(dates)
    px = {f.stem: pd.Series({pd.Timestamp(a): b for a, b in json.loads(f.read_text())}, dtype=float) for f in (DIR / "price").glob("*.json")}
    PX = pd.DataFrame(px).reindex(dates).ffill()
    cs = [c for c in S.columns if c in PX]
    S, PX = S[cs], PX[cs]
    r1 = S / S.shift(1)
    # 份额折算（1 份拆成 3 份之类）不是申赎：份额常比价格早一天变，所以和当天、后两天的价格跳变都对一下
    split = pd.DataFrame(False, index=S.index, columns=S.columns)
    for k in (-1, 0, 1, 2):
        q = PX.shift(-k) / PX.shift(-k + 1)
        split |= ((r1 > 1.25) | (r1 < 0.8)) & ((q > 1.25) | (q < 0.8)) & ((r1 * q - 1).abs() < 0.3)
    flow = ((S - S.shift(1)) * PX * 1e4).where(~split, 0.0)                     # 元
    flow = flow.where((S.shift(1) > 0) & (r1 < 5))                             # 新上市头一天不算
    broad = [c for c in cs if BROAD.search(nm[c])]
    aum = (S * PX * 1e4).sum(axis=1)
    M = pd.DataFrame({"ETF净申购": flow.sum(axis=1), "宽基ETF净申购": flow[broad].sum(axis=1), "行业主题ETF净申购": flow[[c for c in cs if c not in broad]].sum(axis=1), "ETF规模": aum})
    tot = pd.DataFrame([x for f in sorted((DIR / "total").glob("*.json")) for x in json.loads(f.read_text())], columns=["d", "rzye", "rzmre"])
    tot.index = pd.to_datetime(tot.d)
    M["融资余额"], M["融资买入"] = tot.rzye.sort_index().reindex(dates), tot.rzmre.sort_index().reindex(dates)
    n, m = len(dates), len(codes)
    pos = {x: i for i, x in enumerate(codes)}
    di = {x: i for i, x in enumerate(dates.strftime("%Y-%m-%d"))}
    NET, BIG = np.full((n, m), np.nan, np.float32), np.full((n, m), np.nan, np.float32)
    k = 0
    for f in (DIR / "stock").glob("*.json"):
        j = pos.get(f.stem)
        if j is None:
            continue
        for a, x, y in json.loads(f.read_text()):
            i = di.get(a)
            if i is not None:
                NET[i, j], BIG[i, j] = x, y
        k += 1
    MR = np.full((n, m), np.nan, np.float32)
    ms = sorted((DIR / "margin").glob("*.json"))
    for f in ms:
        i = di.get(f.stem)
        if i is None:
            continue
        for c, ye, _ in json.loads(f.read_text()):
            j = pos.get("sh" + c)
            if j is not None:
                MR[i, j] = ye
    val = K["fx"]["今日成交额"]
    M["全市场成交额"] = np.nansum(np.where(K["Ucnt"], val, 0), 1)
    M["主力净流入"] = np.nansum(np.where(K["Ucnt"], BIG, 0), 1)
    M["资金净流入"] = np.nansum(np.where(K["Ucnt"], NET, 0), 1)
    cov = np.isfinite(BIG[K["U"]]).mean()
    pd.to_pickle(dict(M=M, NET=NET, BIG=BIG, MR=MR), BASE / "flow_cache.pkl")
    print(f"ETF {len(cs)} 只（宽基 {len(broad)}），折算 {int(split.sum().sum())} 次；个股资金流 {k} 只，覆盖股票池 {cov:.0%}；融资明细 {len(ms)} 天  {time.time() - t0:.0f}s")
    y = M.groupby(M.index.year)
    print((y[["ETF净申购", "宽基ETF净申购", "行业主题ETF净申购"]].sum() / 1e8).round(0).assign(年末ETF规模亿=(y["ETF规模"].last() / 1e8).round(0), 融资余额亿=(y["融资余额"].last() / 1e8).round(0)).to_string())
    print("ETF 单日净申购最多的 10 天（亿）：", {f"{i:%Y-%m-%d}": round(v / 1e8) for i, v in M["ETF净申购"].nlargest(10).items()})


# ---------------------------------------------------------------- 市场级
def indicators(M):
    """返回 {名称: 决策日可用的序列}。份额、融资用前一天（shift 1）。"""
    a = M["全市场成交额"].replace(0, np.nan)
    sm = lambda x, k: x.rolling(k, min_periods=max(1, int(k * .8))).sum()  # noqa: E731
    o = {}
    for k in (1, 5, 20):
        for c in ("ETF净申购", "宽基ETF净申购", "行业主题ETF净申购"):
            o[f"{c} {k}日"] = (sm(M[c], k) / sm(a, k)).shift(1)
        o[f"主力净流入 {k}日"] = sm(M["主力净流入"], k) / sm(a, k)
    for k in (5, 20):
        o[f"融资余额变化 {k}日"] = (M["融资余额"] / M["融资余额"].shift(k) - 1).shift(1)
    o["融资买入占比 5日"] = (sm(M["融资买入"], 5) / sm(a, 5)).shift(1)
    return o


def pct250(x):
    return x.rolling(250, min_periods=120).rank(pct=True)          # 只和过去一年比


def ctx():
    import short_factors as sf
    F = pd.read_pickle(BASE / "flow_cache.pkl")
    K = sf.load()
    n = len(K["dates"])
    lm = np.log1p(np.nan_to_num(K["mk"]))
    c = np.r_[0, np.cumsum(lm)]
    fwd = {h: np.array([np.exp(c[t + 1 + h] - c[t + 1]) - 1 if t + h < n else np.nan for t in range(n)]) for h in (5, 10, 20)}      # 全市场等权，收盘到收盘
    return F, K, fwd


def tops(K, extra=None):
    sc = np.where(K["U"] & ~K["js"] & ~K["blue"] & ~K["hot"] & ~K["lossy"], K["score"], -np.inf)
    if extra is not None:
        sc = sc + np.where(np.isfinite(extra), extra, .5)
    return sc


def market():
    import panic as pn
    F, K, fwd = ctx()
    s0, sp, n = K["s0"], K["sp"], len(K["dates"])
    I = {k: pct250(x).values for k, x in indicators(F["M"]).items()}
    i = np.arange(n)
    tr, va = (i >= s0) & (i < sp), i >= sp

    def tb(x, h):
        x = x[np.isfinite(x)]
        b = x[: len(x) // h * h].reshape(-1, h).mean(1) if len(x) >= h * 4 else x
        return b.mean() / b.std(ddof=1) * len(b) ** .5
    print("一、资金指标处在过去一年最高 / 最低 20% 时，之后全市场等权涨跌（训练 / 验证）")
    print("平时：", {h: f"{P(np.nanmean(f[tr]))} / {P(np.nanmean(f[va]))}" for h, f in fwd.items()})
    same = 0
    for k, x in I.items():
        o, sg = [], []
        for h in (5, 20):
            f = fwd[h]
            z = [np.nanmean(f[w & g]) for w in (tr, va) for g in (x >= .8, x <= .2)]
            ic = [pd.Series(x[w]).corr(pd.Series(f[w]), method="pearson") for w in (tr, va)]
            sg.append(ic[0] * ic[1] > 0 and min(abs(ic[0]), abs(ic[1])) > .05)
            o.append(f"{h}天 高:{P(z[0])}/{P(z[2])} 低:{P(z[1])}/{P(z[3])} 相关{ic[0]:+.2f}/{ic[1]:+.2f}")
        same += any(sg)
        print(k, "|", " | ".join(o), "| ✓两段同向" if any(sg) else "")
    print("\n二、恐慌日（跌停 ≥ 50 家）时资金在流入还是流出，之后 10 天的反弹")
    ev = np.array(pn.ep_dates(K["ndt"] >= 50, s0, n, 10))
    sc = tops(K)
    y = np.array([np.nanmean(K["fw"][10][t, (lambda j: j[np.argsort(-sc[t, j])[:20]])(np.flatnonzero(np.isfinite(sc[t]) & K["can"][t]))]) - .003 for t in ev])
    te = ev < sp
    print(f"全部 {te.sum()}+{(~te).sum()} 次：{P(y[te].mean())} / {P(y[~te].mean())}")
    for k, x in I.items():
        v = x[ev]
        ok = np.isfinite(v)
        md = np.nanmedian(v[te])
        o = []
        for w in (te, ~te):
            a, b = y[w & ok & (v >= md)], y[w & ok & (v < md)]
            o.append(f"流入多 {len(a)}次 {P(a.mean()) if len(a) else '-'} 胜{(a > 0).mean() if len(a) else 0:.0%}，流入少 {len(b)}次 {P(b.mean()) if len(b) else '-'} 胜{(b > 0).mean() if len(b) else 0:.0%}")
        print(k, "|", " || ".join(o))


# ---------------------------------------------------------------- 个股级
def stock_fx(F, K):
    C = pd.DataFrame(K["C"])
    val = pd.DataFrame(K["fx"]["今日成交额"])
    sm = lambda x, k: x.rolling(k, min_periods=max(1, int(k * .7))).sum()  # noqa: E731
    B, N = pd.DataFrame(F["BIG"]), pd.DataFrame(F["NET"])
    fx = {}
    for k in (1, 5, 10, 20):
        fx[f"主力净流入 {k}日"] = sm(B, k) / sm(val, k)
    for k in (1, 5, 20):
        fx[f"资金净流入 {k}日"] = sm(N, k) / sm(val, k)
    U = K["U"]
    rk = lambda x: x.where(U).rank(axis=1, pct=True)  # noqa: E731
    fx["主力流入但股价跌 20日"] = rk(fx["主力净流入 20日"]) - rk(C / C.shift(20) - 1)
    fx["主力流入天数 20日"] = (B > 0).astype(float).where(B.notna()).rolling(20, min_periods=14).mean()
    MR = pd.DataFrame(F["MR"])
    row = np.flatnonzero(np.isfinite(F["MR"]).any(1))
    W = MR.iloc[row]
    full = lambda x: x.reindex(range(len(MR))).ffill(limit=8).shift(1)  # noqa: E731
    fmvp = val.rolling(20, min_periods=10).mean()
    fx["融资余额变化 5日(沪市)"] = full(W / W.shift(1) - 1)
    fx["融资余额变化 20日(沪市)"] = full(W / W.shift(4) - 1)
    fx["融资余额/日成交(沪市)"] = full(W) / fmvp
    return {k: x.values.astype(np.float32) for k, x in fx.items()}


def stock():
    import short_factors as sf
    F, K, _ = ctx()
    sf.HS = (2, 5, 10, 20)
    n = len(K["dates"])
    y = np.full_like(K["C"], np.nan)
    y[: n - 20] = K["C"][20:] / K["O"][1: n - 19] - 1
    K["fw"][20] = y
    K["fx"] = stock_fx(F, K)
    sf.G.update(K)
    with mp.get_context("fork").Pool(4) as p:
        R = dict(p.imap_unordered(sf._factor, list(K["fx"])))
    s0, sp = K["s0"], K["sp"]
    print("买排名最前 5%（方向按训练期）。超额 = 比股票池平均多赚；净 = 扣 0.3% 后的绝对收益。训练 / 验证")
    for h in sf.HS:
        print(f"### 持有 {h} 天")
        for k in K["fx"]:
            z = R[k][h]
            a, b = z[s0:sp], z[sp:]
            q = 1 if np.nanmean(a[:, 1]) > np.nanmean(a[:, 2]) else 2
            print(f"{k} 买{'多' if q == 1 else '少'}的 | IC {np.nanmean(a[:, 0]):+.3f}/{np.nanmean(b[:, 0]):+.3f} | 超额 {P(np.nanmean(a[:, q]))} t{sf.tv(a[:, q], h):.1f} / {P(np.nanmean(b[:, q]))} t{sf.tv(b[:, q], h):.1f}"
                  f" | 净 {P(np.nanmean(a[:, q] + a[:, 3]) - .003)} / {P(np.nanmean(b[:, q] + b[:, 3]) - .003)} | 另一头超额 {P(np.nanmean(a[:, 3 - q]))} / {P(np.nanmean(b[:, 3 - q]))}")


# ---------------------------------------------------------------- 加到两个策略上
def overlay():
    import js_opt as jo
    import panic as pn
    import small_account as sa
    from anchor_vs_js import stats
    F, K, _ = ctx()
    J = jo.load()
    assert list(J["codes"]) == list(K["codes"]) and len(J["full"]) == len(K["dates"])
    s0, sp, n = K["s0"], K["sp"], len(K["dates"])
    sd = K["dates"][s0:]
    I = {k: pct250(x).values for k, x in indicators(F["M"]).items()}
    b0 = J["full"]
    V = {"基准": b0}
    t, j = np.nonzero(b0[s0:sp])
    t = t + s0
    yv = J["R"][t, j]
    for k, x in I.items():                              # 训练期里信号后收益更差的那 1/3 时间不买
        q = np.isfinite(yv) & np.isfinite(x[t])
        hi, lo = yv[q & (x[t] >= .67)].mean(), yv[q & (x[t] <= .33)].mean()
        ban = (x >= .67) if hi < lo else (x <= .33)
        V[f"市场 {k}：{'高' if hi < lo else '低'}的时候不买"] = b0 & ~np.where(np.isfinite(x), ban, False)[:, None]
    fx = stock_fx(F, K)
    keep_rows = []
    for k, x in fx.items():
        z = pd.DataFrame(np.where(K["Ucnt"], x, np.nan)).rank(axis=1, pct=True).fillna(.5).values
        q = np.isfinite(yv)
        ic = pd.Series(z[t[q], j[q]]).rank().corr(pd.Series(yv[q]).rank())
        z = z if ic > 0 else 1 - z
        V[f"个股 {k}：只留{'多' if ic > 0 else '少'}的一半"] = jo.keep(J, b0, z, .5)
    sa.G.update(J["D"])
    for k, S in V.items():
        sa.G[k] = S
    jobs = [(k, 5, i) for k in V for i in range(60)]
    with mp.get_context("fork").Pool(4) as p:
        rs = p.map(sa.run_one, jobs, chunksize=15)
        Q = pd.DataFrame([dict(k=a[0], **stats(pd.Series(r[0], index=sd))) for a, r in zip(jobs, rs)]).groupby("k", sort=False).median()
        ref = Q.loc["基准"]
        print("一、静水回踩 5 只账户（60 次中位）；✓ = 两段年化都不降且回撤不变大")
        for k, q in Q.iterrows():
            ok = q.train >= ref.train and q.valid >= ref.valid and q.mdd >= ref.mdd and k != "基准"
            print(f"{k} | 训{P(q.train, 1)} 验{P(q.valid, 1)} 全{P(q.cagr, 1)} 回撤{P(q.mdd, 1)} | {jo.line(jo.met(J, V[k]))}{' ✓' if ok else ''}")
    # 独立思考
    import yaml
    bc = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["backtest"]
    ev = np.array(pn.ep_dates(K["ndt"] >= 50, s0, n, 10))
    te = ev < sp

    def topm(sc):
        M = np.zeros_like(K["U"])
        for x in ev:
            q = np.flatnonzero(np.isfinite(sc[x]))
            M[x, q[np.argsort(-sc[x, q], kind="stable")[:20]]] = True
        return M
    pools = {"基准": topm(tops(K))}
    for k, x in fx.items():
        z = pd.DataFrame(np.where(K["U"], x, np.nan)).rank(axis=1, pct=True).values
        for w, sg in (("多", z), ("少", 1 - z)):
            pools[f"加 {k}（{w}的好）"] = topm(tops(K, sg))
    pn.G.update(O=K["O"], C=K["C"], H=K["H"], L=K["L"], T=K["T"] & np.isfinite(K["O"]), LIM=K["LIM"], pools=pools, s0=s0, bc=bc)
    pn.G["sig"] = np.isin(np.arange(n), ev)
    print("\n二、独立思考：打分里加一项（5 只账户 60 次中位）")
    with mp.get_context("fork").Pool(4) as p:
        base = None
        for k in pools:
            rs = p.map(pn.account, [(k, 10, None, None, "one", i) for i in range(60)], chunksize=15)
            q = pd.DataFrame([stats(pd.Series(r[0], index=sd)) for r in rs]).median()
            y = np.array([np.nanmean(np.where(pools[k][a] & K["can"][a], K["fw"][10][a], np.nan)) - .003 for a in ev])
            base = q if base is None else base
            ok = q.train >= base.train and q.valid >= base.valid and q.mdd >= base.mdd and k != "基准"
            print(f"{k} | 训{P(q.train, 1)} 验{P(q.valid, 1)} 全{P(q.cagr, 1)} 回撤{P(q.mdd, 1)} | 每次 {P(y[te].mean())} / {P(y[~te].mean())}{' ✓' if ok else ''}")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
