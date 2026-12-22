"""标准 A / B / C 加"大盘强势 + 板块强势 + ETF 流入"。

    python scripts/abc_env.py
大盘强势：沪深300 收盘在 20 周均线上方；板块强势：所在申万一级行业 20 日涨幅（中位数）排前 1/3；
ETF 流入：上交所 A 股股票 ETF 净申购合计 > 0（第二天早上才公布，用前一天的数据）。
卖法三种：现用卖法（config 里的 ATR 止损等）、优化卖法（reports/optimize_*.md 训练期选出，不止损）、纸上交易卖法（+20% 或满 60 天）。
5 只账户等权，已扣成本。训练期 2017–2022，验证期 2023 至今。需要 flow_test.py prep 的缓存。
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import abc_optimize as ao  # noqa: E402
import backtest as bt  # noqa: E402
import flow_pick as fp  # noqa: E402
import flow_test as ft  # noqa: E402
import small_account as sa  # noqa: E402
from anchor_vs_js import stats  # noqa: E402
from landmine import EXITS  # noqa: E402
from screener import sources, store, strategy  # noqa: E402

G = {}


def P(x, nd=1):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def sector_flow(dates, codes, ind, k):
    """每只股票所在行业的 ETF 近 k 日净申购 ÷ 规模（没有对应 ETF 的行业为 NaN），已滞后一天。"""
    d, nm = ft.etf_long()
    V = d.pivot_table(index="date", columns="code", values="vol").reindex(dates)
    PX = pd.DataFrame({f.stem: pd.Series({pd.Timestamp(a): b for a, b in json.loads(f.read_text())}, dtype=float) for f in (ft.DIR / "price").glob("*.json")}).reindex(dates).ffill()
    c = [x for x in V if x in PX]
    V, PX = V[c], PX[c]
    r1 = V / V.shift(1)
    sp = pd.DataFrame(False, index=V.index, columns=c)
    for j in (-1, 0, 1, 2):
        q = PX.shift(-j) / PX.shift(-j + 1)
        sp |= ((r1 > 1.25) | (r1 < .8)) & ((q > 1.25) | (q < .8)) & ((r1 * q - 1).abs() < .3)
    fl, au = ((V - V.shift(1)) * PX).where(~sp & (V.shift(1) > 0) & (r1 < 5), 0.0), V * PX
    m = {}
    for x in c:
        if ft.BROAD.search(nm[x]) and not fp.re.search("半导|芯|医|能", nm[x]):
            continue
        for s, pat in fp.SEC.items():
            if fp.re.search(pat, nm[x]):
                m.setdefault(s, []).append(x)
                break
    F = pd.DataFrame({s: fl[x].sum(axis=1).rolling(k).sum() / au[x].sum(axis=1).shift(k).where(lambda z: z > 2e4) for s, x in m.items()}).shift(1)
    out = F.reindex(columns=ind.reindex(codes).values)
    out.columns = codes
    return out


def job(which):
    ctx, cfg, res, w, ENV = (G[k] for k in ("ctx", "cfg", "res", "w", "ENV"))
    dates = ctx["dates"]
    base = res[f"buy_{which}"].fillna(False).values.astype(bool)
    R = ao.Runner(which, ctx, cfg, res, w)
    s0 = R.s0
    names = pd.Series(ctx["names"])
    sa.G.update(O=w["open"].values, C=w["close"].ffill().values, H=w["high"].values, lim=np.array([sources.limit_pct(c, names.get(c, "")) for c in ctx["codes"]]),
                bc=cfg["backtest"], start_i=s0, is_last=None, rank_n=None)
    L = [f"\n## 标准 {which} {cfg['strategies'][which]['name']}", "", "| 条件 | 每年信号 | 现用卖法：训 / 验 / 全程，回撤 | 优化卖法：训 / 验 / 全程，回撤 | 纸上卖法：训 / 验 / 全程，回撤 | 每笔（优化卖法，训 / 验） |", "| --- | --- | --- | --- | --- | --- |"]
    for lab, m in ENV.items():
        S = base & m
        S[:s0] = False
        cell = []
        for tag, ex in (("现用", cfg["strategies"][which]["exit"]), ("优化", EXITS[which])):
            z = R.run(S, ex, lab)
            cell.append(z)
        sa.G["S"] = S
        q = pd.DataFrame([stats(pd.Series(sa.run_one(("S", 5, i))[0], index=dates[s0:])) for i in range(40)]).median()
        f = lambda z: f"{P(z['cagr_tr'])} / {P(z['cagr_va'])} / **{P(z['cagr_all'])}**，{P(z['mdd'], 0)}"  # noqa: E731
        L.append(f"| {lab} | {cell[0]['n_year']:.0f} | {f(cell[0])} | {f(cell[1])} | {P(q.train)} / {P(q.valid)} / **{P(q.cagr)}**，{P(q.mdd, 0)} | {P(cell[1].get('tr_avg'), 2)} / {P(cell[1].get('va_avg'), 2)} |")
    return "\n".join(L)


def main():
    t0 = time.time()
    from legacy_abc import legacy
    cfg = legacy(yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")))
    ctx = bt.prepare(cfg, ao.START)
    w = ctx["w"]
    res = strategy.compute(w, names=ctx["names"], factor=ctx["factor"], idx_close=ctx["idx_close"], cfg=cfg, ind_rank=ctx["ind_rank"], rs_rank=ctx["rsr"], fund=ctx["fund"])
    dates, codes = ctx["dates"], list(ctx["codes"])
    M = pd.read_pickle(ft.BASE / "flow_cache.pkl")["M"]
    mk = strategy.market_state(ctx["idx_close"], 20)["ok"].reindex(dates).ffill().fillna(False).values.astype(bool)[:, None]
    ind = store.read_meta("industry").drop_duplicates("code").set_index("code")["industry"]
    sec = (ctx["ind_rank"].reindex(index=dates, columns=codes) >= 0.67).fillna(False).values.astype(bool)
    fl = lambda c, k: M[c].rolling(k, min_periods=1).sum().shift(1).reindex(dates)  # noqa: E731
    e = lambda x: (x > 0).fillna(False).values.astype(bool)[:, None]  # noqa: E731
    e5, e20, b5 = e(fl("ETF净申购", 5)), e(fl("ETF净申购", 20)), e(fl("宽基ETF净申购", 5))
    big = (ft.pct250((M["ETF净申购"].rolling(5).sum() / M["全市场成交额"].rolling(5).sum()).shift(1)).reindex(dates) >= .8).fillna(False).values[:, None]
    own = (sector_flow(dates, codes, ind, 5) > 0).fillna(False).values.astype(bool)
    one = np.ones((len(dates), len(codes)), bool)
    ENV = {"不加条件": one, "大盘强势": one & mk, "板块强势": sec, "ETF 流入（5 日合计 > 0）": one & e5, "大盘强 + 板块强": sec & mk, "大盘强 + ETF 流入": one & mk & e5, "板块强 + ETF 流入": sec & e5,
           "**三个都满足**": sec & mk & e5, "三个都满足（ETF 看 20 日）": sec & mk & e20, "三个都满足（只看宽基 ETF）": sec & mk & b5, "三个都满足（ETF 大额流入，一年前 20%）": sec & mk & big,
           "三个都满足（本行业 ETF 流入）": sec & mk & own, "反过来：大盘弱 + 板块弱 + ETF 流出": ~sec & ~mk & ~e5}
    G.update(ctx=ctx, cfg=cfg, res=res, w=w, ENV=ENV)
    s = dates >= ao.START
    print(f"准备 {time.time() - t0:.0f}s；大盘强势的日子 {mk[s].mean():.0%}，ETF 5 日流入的日子 {e5[s].mean():.0%}，两者同时 {(mk & e5)[s].mean():.0%}", flush=True)
    with mp.get_context("fork").Pool(3) as p:
        for x in p.imap(job, ["A", "B", "C"]):
            print(x, flush=True)
    print(f"\n{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
