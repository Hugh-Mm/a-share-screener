"""账户回测参数对比：止损均线天数 × 跌破判定方式 × 周RSI处理方式。

    python scripts/account_experiments.py --top-mv 0.5 --start 2023-12-22
结果：reports/account_experiments.md / .json
"""
from __future__ import annotations

import argparse
import copy
import itertools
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
import account_backtest as AB  # noqa: E402
from screener import account  # noqa: E402

MODES = {"close": "收盘跌破", "buffer": "低于均线3%", "consec": "连续2天跌破"}
WRSI = {"all": "全部卖出", "half": "减仓一半"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="A2")
    ap.add_argument("--start", default="2023-12-22")
    ap.add_argument("--top-mv", type=float, default=0.5)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--mas", default="20,30,40,50")
    ap.add_argument("--no-add", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    sc = cfg["strategies"][args.strategy]
    start = pd.Timestamp(args.start)
    A, si, X = AB.build_inputs(cfg, sc, start, None, None, args.top_mv, args.strategy)
    dates, c = X["dates"], X["c"]
    mid = dates[si + (len(dates) - si) // 2]
    mas = {n: c.rolling(n).mean().values for n in map(int, args.mas.split(","))}

    rows = []
    for n, mode, wr in itertools.product(mas, MODES, WRSI):
        P = copy.deepcopy(sc["position"])
        P.update(ma_exit=n, ma_exit_mode=mode, wrsi_action=wr, add_back=not args.no_add)
        Ai = dict(A, MA20=mas[n])
        res = []
        for sd in range(args.seeds):
            eq, fills, closed = account.simulate(**Ai, cfg_pos=P, exit_cfg=sc["exit"], bc=cfg["backtest"],
                                                start_i=si, seed=sd)
            e = eq["equity"]
            s = AB.stats(e)
            h1 = e[e.index <= mid]
            h2 = e[e.index >= mid]
            res.append({"ret": s["总收益"], "mdd": s["最大回撤"], "sharpe": s["夏普"], "n": len(closed),
                        "win": float((closed["pnl"] > 0).mean()) if len(closed) else np.nan,
                        "expo": float((1 - eq["cash"] / eq["equity"]).mean()),
                        "h1": h1.iloc[-1] / h1.iloc[0] - 1, "h2": h2.iloc[-1] / h2.iloc[0] - 1,
                        "stage2": int(closed["stage2"].sum()) if len(closed) else 0})
        r = pd.DataFrame(res)
        row = {"ma": n, "mode": mode, "wrsi": wr, **{k: float(r[k].median()) for k in r.columns},
               "ret_min": float(r["ret"].min()), "ret_max": float(r["ret"].max()),
               "pos_h1": int((r["h1"] > 0).sum()), "pos_h2": int((r["h2"] > 0).sum())}
        rows.append(row)
        print(f"MA{n} {MODES[mode]} 周RSI{WRSI[wr]}: 中位 {row['ret']:+.1%}（{row['ret_min']:+.1%}~{row['ret_max']:+.1%}）"
              f" 回撤 {row['mdd']:.1%}  {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows).sort_values("ret", ascending=False)
    hs = X["idx"].reindex(dates[si:]).ffill()
    hs_ret = hs.iloc[-1] / hs.iloc[0] - 1
    hs1 = hs[hs.index <= mid]
    hs2 = hs[hs.index >= mid]
    P_ = lambda x: f"{x * 100:+.1f}%"  # noqa: E731
    L = [f"# 账户回测参数对比：{sc['name']}（{args.strategy}）", "",
         f"区间 {dates[si].date()} ~ {dates[-1].date()}，股票池：每天流通市值前 {args.top_mv:.0%}；"
         f"{'不回撤加仓' if args.no_add else '完整规则（含回撤加仓）'}；每组随机跑 {args.seeds} 次取中位数。",
         f"前半段 {dates[si].date()} ~ {mid.date()}，后半段 {mid.date()} ~ {dates[-1].date()}。",
         f"同期沪深300：全程 {P_(hs_ret)}，前半段 {P_(hs1.iloc[-1] / hs1.iloc[0] - 1)}，后半段 {P_(hs2.iloc[-1] / hs2.iloc[0] - 1)}。", "",
         "| 止损均线 | 跌破判定 | 周RSI≥70 | 总收益(中位) | 5次范围 | 最大回撤 | 夏普 | 前半段 | 后半段 | 两段都赚的次数 | 笔数 | 胜率 | 平均仓位 | 进阶段2 |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in df.itertuples():
        L.append(f"| {r.ma}日 | {MODES[r.mode]} | {WRSI[r.wrsi]} | {P_(r.ret)} | {P_(r.ret_min)} ~ {P_(r.ret_max)} | "
                 f"{r.mdd * 100:.1f}% | {r.sharpe:.2f} | {P_(r.h1)} | {P_(r.h2)} | {min(r.pos_h1, r.pos_h2)}/{args.seeds} | "
                 f"{r.n:.0f} | {r.win * 100:.0f}% | {r.expo * 100:.0f}% | {r.stage2:.0f} |")
    L += ["", f"用时 {time.time() - t0:.0f} 秒。"]
    tag = "_noadd" if args.no_add else ""
    out = ROOT / "reports" / f"account_experiments{tag}"
    out.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
