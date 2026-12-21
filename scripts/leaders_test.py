"""龙头池历史检验：池子里的股票之后 N 个交易日，比同期"可交易股票平均"多涨多少（超额收益）。

做法：每个交易日 t 收盘确定龙头池，t+1 开盘买入，持有到 t+N 收盘（不止损、不止盈，只看选股本身）。
      当天池内平均收益 − 当天全部可交易股票（非ST、上市满60天、流动性达标）平均收益 = 当天超额。
      对所有有池子的交易日取平均；训练期 2017–2022、验证期 2023–至今分开算。
逐条去掉某个条件再算一遍，看这个条件有没有帮助。

    python scripts/leaders_test.py --horizon 20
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

TRAIN = ("2017-01-01", "2022-12-31")
VALID = ("2023-01-01", "2099-12-31")
NAMES = {"sector": "板块强势", "leader": "龙头（涨幅或价值）", "volume": "上涨放量下跌缩量", "trend": "周线向上",
         "cool": "防过热", "profit": "非连续4季亏损", "liquid": "流动性", "risk": "排雷（解禁）"}


def evaluate(mask: pd.DataFrame, fwd: pd.DataFrame, univ: pd.DataFrame, lo, hi) -> dict:
    sel = mask & fwd.notna()
    d = (sel.index >= pd.Timestamp(lo)) & (sel.index <= pd.Timestamp(hi))
    sel, f, u = sel[d], fwd[d], univ[d] & fwd[d].notna()
    n = sel.sum(axis=1)
    pool_ret = f.where(sel).sum(axis=1) / n
    base_ret = f.where(u).sum(axis=1) / u.sum(axis=1)
    ex = (pool_ret - base_ret)[n > 0]
    return {"days": int((n > 0).sum()), "avg_n": float(n[n > 0].mean()) if (n > 0).any() else 0,
            "ret": float(pool_ret[n > 0].mean()) if (n > 0).any() else np.nan,
            "excess": float(ex.mean()) if len(ex) else np.nan, "hit": float((ex > 0).mean()) if len(ex) else np.nan,
            "win": float((f.where(sel) > 0).sum().sum() / max(sel.sum().sum(), 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--start", default="2016-01-01")
    args = ap.parse_args()
    t0 = time.time()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    df = store.load_daily(args.start)
    w = strategy.to_wide(df)
    del df
    codes, dates = list(w["close"].columns), w["close"].index
    fac = store.read_meta("factors").set_index("code")["factor"].reindex(codes)
    uni = store.read_meta("universe").set_index("code")["name"]
    idx = store.read_meta("index").set_index("date")["close"].astype(float)
    idx.index = pd.to_datetime(idx.index)
    qfq = w["close"] / fac.values
    fund = fundpanel.build(dates, codes, qfq, cfg, live=False)
    res = strategy.compute(w, names=uni, factor=fac, idx_close=idx, cfg=cfg, fund=fund)
    pe_in = fundpanel.pe_inputs(dates, codes, cfg, live=False)
    sh = store.read_meta("shares").set_index("code")
    out = leaders.compute(close=w["close"], volume=w["volume"], qfq_close=qfq, names=uni,
                          industry=store.read_meta("industry"), trend=res["trend"], amt20=res["amt20"], fund=fund,
                          pe_in=pe_in, total_shares=sh["total_shares"], cfg=cfg)
    print(f"计算完成 {time.time() - t0:.0f}s", flush=True)

    h = args.horizon
    o, c = w["open"], w["close"]
    fwd = c.ffill().shift(-h) / o.shift(-1) - 1                 # t+1 开盘买，t+h 收盘
    fwd = fwd.where(o.shift(-1).notna())                         # 第二天停牌买不了
    univ = out["base"] & out["conds"]["liquid"]                  # 对照：全部可交易股票
    conds, base = out["conds"], out["base"]

    def pool_without(skip=None, leader_only=None):
        m = base.copy()
        for k, v in conds.items():
            if k == skip:
                continue
            if k == "leader" and leader_only is not None:
                v = leader_only
            m &= v
        return m

    variants = [("完整龙头池", pool_without())]
    for k in conds:
        variants.append((f"去掉：{NAMES[k]}", pool_without(skip=k)))
    for n in cfg["leaders"]["periods"]:
        variants.append((f"只用 {n} 日涨幅龙头", pool_without(leader_only=out["lead"][n])))
    variants.append(("只用 价值龙头", pool_without(leader_only=out["value"])))
    variants.append(("对照：全部可交易股票", univ))

    rows = []
    for name, m in variants:
        tr, va = evaluate(m, fwd, univ, *TRAIN), evaluate(m, fwd, univ, *VALID)
        rows.append((name, tr, va))
        print(name, f"{tr['excess']:+.2%} / {va['excess']:+.2%}", flush=True)

    P = lambda x: "-" if x is None or not np.isfinite(x) else f"{x * 100:+.2f}%"  # noqa: E731
    L = ["# 龙头池历史检验", "",
         f"每天收盘确定龙头池，第二天开盘买入、持有 {h} 个交易日（不止损、不止盈，只看选股本身）。",
         "**超额** = 池内平均收益 − 同一天全部可交易股票（非ST、上市满 60 天、流动性达标）的平均收益。",
         f"训练期 {TRAIN[0]}~{TRAIN[1]}，验证期 {VALID[0]}~{dates[-1].date()}。"
         "\"去掉某条件\"后超额变小，说明这个条件有用；变大说明它在拖后腿。", "",
         "| 方案 | 训练：平均只数 | 训练：持有收益 | **训练：超额** | 训练：超额为正的天数 | 验证：平均只数 | 验证：持有收益 | **验证：超额** | 验证：超额为正的天数 |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, tr, va in rows:
        L.append(f"| {name} | {tr['avg_n']:.0f} | {P(tr['ret'])} | **{P(tr['excess'])}** | {tr['hit'] * 100:.0f}% | "
                 f"{va['avg_n']:.0f} | {P(va['ret'])} | **{P(va['excess'])}** | {va['hit'] * 100:.0f}% |")
    L += ["", "## 局限", "",
          "- 行业成分用的是现在的申万分类（历史上有调整）；股票池不含已退市股；总股本用现在的数值近似计算历史市值和 PE。",
          "- 持有期重叠（每天都开一组新持仓），超额为正天数的比例会比实际独立样本更\"稳定\"。",
          "- 未扣交易成本（来回约 0.35%）。", f"- 用时 {time.time() - t0:.0f} 秒。"]
    outp = ROOT / "reports" / "leaders_test.md"
    outp.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
