"""用新浪的真实收盘价 / 换手率 / 成交额，算出每只股票历史上的"成交额因子"和流通股本，存成 data/meta/shares_hist.parquet（只存变化的日子）。

    python scripts/fetch_flows.py real && python scripts/build_shares_hist.py
factor：成交额 = 成交量(手) × 100 × 后复权收盘 ÷ factor。等于当时的复权因子（同花顺已把成交量按送转调整过的股票，也一并修正）
fshares：当时的流通股本 = 成交量 × 100 ÷ 换手率（和我们库里的成交量同口径）
为什么需要：以前用"现在的因子、现在的股本"倒推历史成交额和换手率，后来送股拆股的股票会被算小，等于偷看了未来。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from screener import store, strategy  # noqa: E402

DIR = Path(os.environ.get("COMBO_CACHE", tempfile.gettempdir())) / "flows" / "real"
np.seterr(all="ignore")


def steps(x: pd.Series, tol: float) -> pd.Series:
    """去噪后只留台阶：滚动中位数，相对上一个台阶变化超过 tol 才算新台阶。"""
    m = x.rolling(9, center=True, min_periods=3).median().dropna()
    out, last = {}, None
    v = m.values
    for i, (d, a) in enumerate(zip(m.index, v)):
        if last is None or abs(a / last - 1) > tol:
            last = float(np.median(v[i:i + 5]))
            out[d] = last
    return pd.Series(out)


def main():
    df = store.load_daily("2016-01-01", real=False)
    w = strategy.to_wide(df)
    C, V = w["close"], w["volume"]
    rows, miss = [], 0
    for c in C.columns:
        f = DIR / f"{c}.json"
        x = json.loads(f.read_text()) if f.exists() else []
        if not x:
            miss += 1
            continue
        s = pd.DataFrame(x, columns=["date", "px", "turn", "amt"])
        s.index = pd.to_datetime(s.date)
        s = s[~s.index.duplicated()].sort_index()
        a = pd.DataFrame({"c": C[c], "v": V[c]}).join(s[["px", "turn", "amt"]], how="inner")
        a = a[(a.v > 0) & (a.c > 0) & (a.px > 0)]
        if len(a) < 5:
            miss += 1
            continue
        fac = a.c / a.px                                             # 后复权 / 真实收盘
        unit = (a.amt / (a.v * 100 * a.px)).rolling(61, center=True, min_periods=5).median()        # 正常约 1；成交量被送转调整过时会偏离
        fac = fac / unit.where((unit - 1).abs() > .15, 1.0).fillna(1.0)
        fs = (a.v * 100 / (a.turn / 1e4)).where(a.turn > 0)
        for k, z, tol in (("factor", fac, .003), ("fshares", fs.dropna(), .01)):
            q = steps(z, tol)
            rows += [(c, d, k, y) for d, y in q.items()]
    t = pd.DataFrame(rows, columns=["code", "date", "kind", "value"])
    store.write_meta("shares_hist", t)
    print(f"{t.code.nunique()} 只，台阶 {len(t)} 个（factor {(t.kind == 'factor').sum()}，fshares {(t.kind == 'fshares').sum()}），没有数据 {miss} 只")


if __name__ == "__main__":
    main()
