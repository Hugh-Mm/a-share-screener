"""逐条测试选股条件：每条单独加在基准上，分"训练期 / 验证期"对比；再把通过的条件依次叠加验证。

判定规则（与 ROADMAP 一致）：
  - 训练期（2017–2022）和验证期（2023–至今）的"平均每笔收益"都要比对照组高；
  - 两段合计信号 ≥ 200 笔，否则不采信。

    python scripts/experiments.py            # 结果写到 reports/experiments.md / .json
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import backtest as BT  # noqa: E402

TRAIN = ("2017-01-01", "2022-12-31")
VALID = ("2023-01-01", "2099-12-31")
MIN_TRADES = 200

# 基准：原始规则，基本面、相对强度都关闭
BASE = {"daily.setup": "rsi", "daily.oversold": 30, "exit.atr_mult": 2.0, "strength.rs_rank_min": 0,
        "fundamental.loss_filter": False, "fundamental.goodwill_filter": False,
        "fundamental.mcap_filter": False, "fundamental.unlock_filter": False}

# (分组, 名称, 改动)。同一分组是互相替代的选项，最多选一个。
VARIANTS = [
    ("买点", "RSI 阈值 35", {"daily.oversold": 35}),
    ("买点", "RSI 阈值 40", {"daily.oversold": 40}),
    ("买点", "回踩均线 + 缩量", {"daily.setup": "pullback"}),
    ("买点", "RSI<30 或 回踩均线", {"daily.setup": "either"}),
    ("相对强度", "120日涨幅前 20%", {"strength.rs_rank_min": 0.8}),
    ("止损", "止损 2.5×ATR", {"exit.atr_mult": 2.5}),
    ("止损", "止损 3×ATR", {"exit.atr_mult": 3.0}),
    ("亏损过滤", "剔除连续5季扣非亏损", {"fundamental.loss_filter": True}),
    ("商誉", "1–4月剔除商誉>30%", {"fundamental.goodwill_filter": True}),
    ("市值", "流通市值≥30亿", {"fundamental.mcap_filter": True}),
    ("解禁", "30天内解禁≥10%剔除", {"fundamental.unlock_filter": True}),
]


def apply(cfg: dict, over: dict) -> dict:
    c = copy.deepcopy(cfg)
    for k, v in over.items():
        a, b = k.split(".")
        c.setdefault(a, {})[b] = v
    return c


def period_stats(trades, closes, ctx, cfg, lo, hi) -> dict:
    dates = ctx["dates"]
    t = trades[(trades["signal"] >= pd.Timestamp(lo)) & (trades["signal"] <= pd.Timestamp(hi))]
    st = BT.trade_stats(t)
    out = {"n": int(st.get("交易数", 0)), "win": st.get("胜率"), "avg": st.get("平均收益"),
           "pf": st.get("盈亏比(总盈/总亏)")}
    i0 = int(dates.searchsorted(pd.Timestamp(lo)))
    i1 = int(dates.searchsorted(pd.Timestamp(hi), side="right")) - 1
    mp = cfg["backtest"]["max_positions"]
    for tag, tt in [("A", t), ("B", t[t["mkt_ok"]])]:
        if tt.empty:
            out[f"cagr_{tag}"], out[f"mdd_{tag}"] = 0.0, 0.0
            continue
        curve, _ = BT.portfolio(tt, closes, dates, mp, i0)
        eq = curve["equity"].iloc[: i1 - i0 + 1]
        s = BT.stats_curve(eq)
        out[f"cagr_{tag}"], out[f"mdd_{tag}"] = s["年化"], s["最大回撤"]
    return out


def run(ctx, cfg, start_i):
    trades, closes = BT.gen_trades(ctx, cfg, start_i, verbose=False)
    return {"train": period_stats(trades, closes, ctx, cfg, *TRAIN),
            "valid": period_stats(trades, closes, ctx, cfg, *VALID)}


def better(r, ref) -> tuple[bool, str]:
    n = r["train"]["n"] + r["valid"]["n"]
    if n < MIN_TRADES:
        return False, f"信号太少（{n} 笔）"
    a = [(r[p]["avg"] or -9) > (ref[p]["avg"] or -9) for p in ("train", "valid")]
    if all(a):
        return True, "两段都改善"
    return False, "训练期未改善" if not a[0] else "验证期未改善"


def pct(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x * 100:.{nd}f}%"


def row(name, r, verdict=""):
    t, v = r["train"], r["valid"]
    return (f"| {name} | {t['n']} | {pct(t['win'], 1)} | {pct(t['avg'])} | {pct(t['cagr_B'])} | "
            f"{v['n']} | {pct(v['win'], 1)} | {pct(v['avg'])} | {pct(v['cagr_B'])} | {verdict} |")


HEAD = ["| 方案 | 训练期笔数 | 胜率 | 平均每笔 | 组合B年化 | 验证期笔数 | 胜率 | 平均每笔 | 组合B年化 | 结论 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]


def main():
    t0 = time.time()
    cfg0 = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    base_cfg = apply(cfg0, BASE)
    start = pd.Timestamp(TRAIN[0])
    ctx = BT.prepare(base_cfg, start)
    start_i = int(ctx["dates"].searchsorted(start))

    results = {}
    base = run(ctx, base_cfg, start_i)
    results["基准"] = {"over": BASE, "r": base}
    print("基准", base, f"{time.time() - t0:.0f}s", flush=True)

    single = []
    for grp, name, over in VARIANTS:
        r = run(ctx, apply(base_cfg, over), start_i)
        ok, why = better(r, base)
        single.append((grp, name, over, r, ok, why))
        results[name] = {"group": grp, "over": over, "r": r, "pass": ok, "why": why}
        print(name, ok, why, r["train"]["n"], r["valid"]["n"], pct(r["train"]["avg"]), pct(r["valid"]["avg"]),
              f"{time.time() - t0:.0f}s", flush=True)

    # 每组选一个：通过的里面，两段平均每笔收益之和最高的
    picks = []
    for grp in dict.fromkeys(g for g, *_ in VARIANTS):
        cand = [x for x in single if x[0] == grp and x[4]]
        if cand:
            best = max(cand, key=lambda x: (x[3]["train"]["avg"] or 0) + (x[3]["valid"]["avg"] or 0))
            picks.append(best)

    # 依次叠加，每加一条都要比当前组合在两段都更好
    cum_over = dict(BASE)
    cum_r = base
    steps = []
    for grp, name, over, _, _, _ in picks:
        trial = {**cum_over, **over}
        r = run(ctx, apply(cfg0, trial), start_i)
        ok, why = better(r, cum_r)
        steps.append((name, r, ok, why))
        print("叠加", name, ok, why, f"{time.time() - t0:.0f}s", flush=True)
        if ok:
            cum_over, cum_r = trial, r

    # ---- 报告
    L = ["# 选股条件逐条测试", "",
         f"训练期 {TRAIN[0]} ~ {TRAIN[1]}，验证期 {VALID[0]} ~ {ctx['dates'][-1].date()}。"
         f"每条条件单独加在基准上；两段的平均每笔收益都比基准高、且合计 ≥ {MIN_TRADES} 笔才算通过。",
         "组合B = 只在沪深300强势时开仓、最多持有 10 只的组合年化收益。", "",
         "## 单条测试", ""] + HEAD + [row("基准（原规则）", base)]
    for grp, name, over, r, ok, why in single:
        L.append(row(f"{grp}：{name}", r, ("✓ " if ok else "✗ ") + why))
    L += ["", "## 依次叠加（每组选一个通过的，逐个加入）", ""] + HEAD + [row("基准（原规则）", base)]
    for name, r, ok, why in steps:
        L.append(row(f"+ {name}", r, ("✓ 保留" if ok else "✗ 不保留，") + ("" if ok else why)))
    if not steps:
        L.append("| 没有条件通过单条测试 | | | | | | | | | |")
    L += ["", "## 最终采用的改动", ""]
    final = {k: v for k, v in cum_over.items() if BASE.get(k) != v}
    L += [f"- `{k}: {v}`" for k, v in final.items()] or ["- 无（全部保持原规则）"]
    L += ["", "说明：回测股票池不含已退市股；基本面数据按法定披露截止日使用；"
          "质押比例、股东户数、融资余额、资金流没有历史数据，不参与回测。",
          f"用时 {time.time() - t0:.0f} 秒。"]
    out = ROOT / "reports" / "experiments.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    js = {"train": TRAIN, "valid": [VALID[0], str(ctx["dates"][-1].date())], "base": base,
          "single": [{"group": g, "name": n, "over": o, "r": r, "pass": ok, "why": why}
                     for g, n, o, r, ok, why in single],
          "steps": [{"name": n, "r": r, "keep": ok, "why": why} for n, r, ok, why in steps],
          "final": final}
    out.with_suffix(".json").write_text(json.dumps(js, ensure_ascii=False, default=float), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
