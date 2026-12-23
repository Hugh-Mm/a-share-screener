"""同一个方向（冷清、便宜、波动小），只是多拿几只、不挑买点，两段时间都怎么样。不搜索参数：4 周调仓、跌出 3 倍名次才换，和压舱石一样。

    python scripts/oos_simple.py old|full
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import backtest_main as bm
import oos_test
from anchor_vs_js import stats
from factor_portfolio import simulate
from screener import store

P = lambda x: f"{x * 100:+.1f}%"  # noqa: E731


def main(kind):
    oos_test.patch(kind)
    K = pd.read_pickle(bm.BASE / "best.pkl")
    D = K["D"]
    s0, d = D["start_i"], D["dates"][D["start_i"]:]
    ok = K["univ"] & ~K["lossy"]
    wk = [i for i in range(s0 - 1, len(D["dates"]) - 1) if D["is_last"][i]]
    F = {"三因子（低波动+低换手+低 PB）": -K["rp"], "只看低换手（压舱石的打分）": -K["turn"][120]}
    out = {}
    for fn, x in F.items():
        for N in (3, 5, 10, 20, 30, 50):
            cv = []
            for off in range(4):
                rb = wk[off::4]
                s = pd.DataFrame(np.where(ok[rb], x[rb], np.nan)).rank(axis=1, pct=True)
                cv.append(simulate(D["O"], D["C"], D["H"], D["lim"], s, rb, N, 3, D["bc"], s0)[0])
            q = pd.DataFrame([stats(pd.Series(c, index=d)) for c in cv])
            m = q.mean()
            out[(fn, N)] = np.mean(cv, axis=0)
            if fn.startswith("三因子") and N == 20:
                pd.to_pickle(m.to_dict(), bm.BASE / "simple_stats.pkl")
            print(f"{kind} {fn} {N:>2} 只：年化 {P(m.cagr)}（起始周不同 {P(q.cagr.min())} ~ {P(q.cagr.max())}）前半 {P(m.train)} 后半 {P(m.valid)} 回撤 {P(m.mdd)} 夏普 {m.sharpe:.2f}", flush=True)
    pd.to_pickle(dict(d=d, cv=out), bm.BASE / "simple.pkl")


if __name__ == "__main__":
    main(sys.argv[1])
