"""因子检验：哪些因素能预测 A 股未来 N 天的相对收益。

股票池：每天全部可交易股票（非ST、上市满 60 天、20 日均成交额 ≥ 3000 万、流通市值 ≥ 10 亿）。
采样：2017 年起每 5 个交易日一次；收益 = 第二天开盘买入、持有 N 个交易日（默认 20）。
指标：
  IC      每个采样日，因子排名与未来收益排名的相关系数，再取平均（> 0：因子越大越好）
  IC_IR   IC 平均 ÷ IC 标准差，越大越稳定
  IC>0    IC 为正的采样日占比
  五分组  按因子从小到大分 5 组，每组相对当天平均的超额收益；"多空" = 好的一端 − 差的一端
训练期 2017–2022、验证期 2023–至今，两段方向一致才算有用。

    python scripts/factor_test.py --horizon 20
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from screener import fundpanel, leaders, store, strategy  # noqa: E402
from screener import indicators as ind  # noqa: E402

TRAIN = ("2017-01-01", "2022-12-31")
VALID = ("2023-01-01", "2099-12-31")


def build_factors(w, cfg, fac, uni, idx, industry, shares):
    c, h, l, v, o = w["close"], w["high"], w["low"], w["volume"], w["open"]
    codes, dates = list(c.columns), c.index
    cf = c.ffill()
    qfq = c / fac.values
    r = c / ind.prev_valid(c) - 1
    fund = fundpanel.build(dates, codes, qfq, cfg, live=False)
    res = strategy.compute(w, names=uni, factor=fac, idx_close=idx, cfg=cfg, fund=fund)
    pe_in = fundpanel.pe_inputs(dates, codes, cfg, live=False)

    # 归母净资产（按披露截止日）
    fin = fundpanel._read("fin_q").dropna(subset=["equity"]).copy()
    fin["avail"] = fin["period"].map(fundpanel.avail_date)
    equity = fundpanel._asof_wide(fin, "equity", dates, codes)
    rev_q = fin.sort_values(["code", "period"]).dropna(subset=["rev_q"]).copy()
    rev_q["rev_yoy"] = rev_q["rev_q"] / rev_q.groupby("code")["rev_q"].shift(4) - 1
    rev_q.loc[~np.isfinite(rev_q["rev_yoy"]), "rev_yoy"] = np.nan
    rev_yoy = fundpanel._asof_wide(rev_q, "rev_yoy", dates, codes)

    total_mv = qfq * shares["total_shares"].reindex(codes).values
    float_mv = fund["float_mv"]
    amount = v * 100 * qfq

    F = {}
    F["5日涨幅（短期反转）"] = cf / cf.shift(5) - 1
    F["20日涨幅（短期反转）"] = cf / cf.shift(20) - 1
    F["60日涨幅"] = cf / cf.shift(60) - 1
    F["动量（120日至20日前）"] = cf.shift(20) / cf.shift(120) - 1
    F["20日波动率"] = r.rolling(20, min_periods=15).std()
    F["60日波动率"] = r.rolling(60, min_periods=40).std()
    F["20日最大单日涨幅"] = r.rolling(20, min_periods=15).max()
    F["20日换手率"] = (amount / float_mv).rolling(20, min_periods=10).mean()
    F["20日成交额"] = amount.rolling(20, min_periods=10).mean()
    F["流通市值"] = float_mv
    F["盈利收益率 EP（1/PE）"] = pe_in["np_ttm"] / total_mv
    F["账面市值比 BP（1/PB）"] = equity / total_mv
    F["ROE（近4季）"] = (pe_in["np_ttm"] / equity).where(equity > 0)
    F["扣非同比变化/市值"] = pe_in["dedt_yoy"] / total_mv
    F["营收同比增长"] = rev_yoy.clip(-1, 5)
    F["离20日线距离"] = c / c.rolling(20, min_periods=20).mean() - 1
    F["离250日高点距离"] = cf / h.rolling(250, min_periods=120).max() - 1
    F["RSI(14)"] = res["rsi"]
    F["周RSI"] = res["wrsi"]
    F["上涨日量/下跌日量"] = v.where(r > 0).rolling(20, min_periods=5).mean() / \
        v.where(r < 0).rolling(20, min_periods=5).mean()
    # 行业强度（申万二级 20 日涨幅排名）
    sw2 = industry.set_index("code")["sw2"].reindex(codes)
    elig = c.notna().cumsum() >= 60
    idx2 = leaders.sector_index(r, sw2, elig)
    rk2 = (idx2 / idx2.shift(20) - 1).rank(axis=1, pct=True)
    F["二级行业20日强度"] = pd.DataFrame(rk2.reindex(columns=sw2.values).values, index=dates, columns=codes)

    names = uni.reindex(codes).fillna("")
    not_st = ~(names.str.upper().str.contains("ST") | names.str.contains("退")).values
    univ = elig & c.notna() & not_st & (res["amt20"] >= 3e7) & (float_mv >= 1e9)
    return F, univ


def evaluate(f, fwd, univ, rows, lo, hi):
    sel = rows[(rows >= pd.Timestamp(lo)) & (rows <= pd.Timestamp(hi))]
    x = f.loc[sel].where(univ.loc[sel])
    y = fwd.loc[sel].where(univ.loc[sel])
    ok = x.notna() & y.notna()
    x, y = x.where(ok), y.where(ok)
    rx, ry = x.rank(axis=1), y.rank(axis=1)
    rx = rx.sub(rx.mean(axis=1), axis=0)
    ry = ry.sub(ry.mean(axis=1), axis=0)
    ic = (rx * ry).sum(axis=1) / np.sqrt((rx ** 2).sum(axis=1) * (ry ** 2).sum(axis=1))
    ic = ic[ok.sum(axis=1) >= 100]
    q = x.rank(axis=1, pct=True)
    ex = y.sub(y.mean(axis=1), axis=0)
    qs = []
    for k in range(5):
        m = (q > k / 5) & (q <= (k + 1) / 5)
        qs.append(float((ex.where(m).sum(axis=1) / m.sum(axis=1)).mean()))
    yr = ic.groupby(ic.index.year).mean()
    return {"ic": float(ic.mean()), "ir": float(ic.mean() / ic.std()) if ic.std() > 0 else np.nan,
            "pos": float((ic > 0).mean()), "q": qs, "n": int(ok.sum(axis=1).mean()), "yearly": yr.to_dict()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--step", type=int, default=5)
    args = ap.parse_args()
    t0 = time.time()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    df = store.load_daily("2016-01-01")
    w = strategy.to_wide(df)
    del df
    codes = list(w["close"].columns)
    fac = store.read_meta("factors").set_index("code")["factor"].reindex(codes)
    uni = store.read_meta("universe").set_index("code")["name"]
    idx = store.read_meta("index").set_index("date")["close"].astype(float)
    idx.index = pd.to_datetime(idx.index)
    F, univ = build_factors(w, cfg, fac, uni, idx, store.read_meta("industry"), store.read_meta("shares").set_index("code"))
    print(f"因子计算完成 {time.time() - t0:.0f}s", flush=True)

    h = args.horizon
    o, c = w["open"], w["close"]
    fwd = (c.ffill().shift(-h) / o.shift(-1) - 1).where(o.shift(-1).notna())
    dates = c.index
    rows = dates[(dates >= pd.Timestamp(TRAIN[0])) & (np.arange(len(dates)) < len(dates) - h)][::args.step]

    out = []
    for name, f in F.items():
        tr = evaluate(f, fwd, univ, rows, *TRAIN)
        va = evaluate(f, fwd, univ, rows, *VALID)
        out.append((name, tr, va))
        print(f"{name}: IC {tr['ic']:+.3f} / {va['ic']:+.3f}", flush=True)

    def verdict(tr, va):
        same = np.sign(tr["ic"]) == np.sign(va["ic"])
        strong = min(abs(tr["ic"]), abs(va["ic"])) >= 0.02 and min(abs(tr["ir"]), abs(va["ir"])) >= 0.15
        if same and strong:
            return "✓ 有用（越大越好）" if tr["ic"] > 0 else "✓ 有用（越小越好）"
        if same:
            return "方向一致但偏弱"
        return "✗ 两段方向相反"

    out.sort(key=lambda x: -min(abs(x[1]["ic"]), abs(x[2]["ic"])) * (np.sign(x[1]["ic"]) == np.sign(x[2]["ic"])))
    P = lambda x: f"{x * 100:+.2f}%"  # noqa: E731
    L = ["# 因子检验", "",
         f"股票池：每天全部可交易股票（非ST、上市满 60 天、20 日均成交额 ≥ 3000 万、流通市值 ≥ 10 亿），平均约 "
         f"{out[0][2]['n']} 只。2017 年起每 {args.step} 个交易日采样一次，第二天开盘买入、持有 {h} 个交易日。", "",
         "- **IC**：因子排名和未来收益排名的相关系数（正：越大越好；负：越小越好）。A 股里 |IC| ≥ 0.03 就算比较有用的因子。",
         "- **IC>0**：IC 为正的采样日占比。**五分组**：从因子最小的一组（Q1）到最大的一组（Q5），相对当天平均的超额收益。",
         f"- 训练期 {TRAIN[0]}~{TRAIN[1]}，验证期 {VALID[0]}~{dates[-1].date()}。两段方向一致、|IC| ≥ 0.02 且 |IC_IR| ≥ 0.15 记为\"有用\"。", "",
         "## 总表", "",
         "| 因子 | 训练 IC | 训练 IC_IR | 训练 IC>0 | 验证 IC | 验证 IC_IR | 验证 IC>0 | 结论 |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, tr, va in out:
        L.append(f"| {name} | {tr['ic']:+.3f} | {tr['ir']:+.2f} | {tr['pos'] * 100:.0f}% | {va['ic']:+.3f} | "
                 f"{va['ir']:+.2f} | {va['pos'] * 100:.0f}% | {verdict(tr, va)} |")
    L += ["", f"## 五分组超额收益（每 {h} 个交易日）", "",
          "| 因子 | 期间 | Q1（最小） | Q2 | Q3 | Q4 | Q5（最大） | Q5−Q1 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, tr, va in out:
        for tag, x in (("训练", tr), ("验证", va)):
            q = x["q"]
            L.append(f"| {name if tag == '训练' else ''} | {tag} | " + " | ".join(P(v) for v in q) + f" | {P(q[4] - q[0])} |")
    years = sorted({y for _, tr, va in out for y in list(tr["yearly"]) + list(va["yearly"])})
    L += ["", "## 逐年 IC（看稳定性）", "", "| 因子 | " + " | ".join(str(y) for y in years) + " |",
          "| --- |" + " --- |" * len(years)]
    for name, tr, va in out:
        yy = {**tr["yearly"], **va["yearly"]}
        L.append(f"| {name} | " + " | ".join(f"{yy[y]:+.3f}" if y in yy else "-" for y in years) + " |")
    L += ["", "## 局限", "",
          "- 股票池不含已退市股；行业用现在的申万分类；总股本、流通股本用现在的数值近似历史市值、PE、PB、换手率。",
          "- 财务数据按法定披露截止日使用，比实际公告晚，财务类因子的效果可能被低估。",
          "- 未扣交易成本。", f"- 用时 {time.time() - t0:.0f} 秒。"]
    outp = ROOT / "reports" / f"factor_test{'' if h == 20 else f'_{h}'}.md"
    outp.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
