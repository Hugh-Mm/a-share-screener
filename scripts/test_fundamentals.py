"""每周财报更新：没取到的股票、空的字段沿用旧数据的测试（不联网）。
    python scripts/test_fundamentals.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import fetch_fundamentals as ff  # noqa: E402

T = pd.Timestamp
Q = [T("2026-03-31"), T("2026-06-30"), T("2026-09-30")]
CODES = ["sh600001", "sh600002", "sh600003", "sh600004"]
fin = lambda c, ps, v: pd.DataFrame({"code": c, "period": ps, "dedt_q": v, "np_q": v, "rev_q": v, "goodwill": 0.0, "equity": v * 10})  # noqa: E731


def income(c):
    if c == "sh600002":
        raise RuntimeError("502")                                    # 整只没取到
    if c == "sh600003":
        return pd.DataFrame(columns=["period", "dedt_q", "np_q", "rev_q"])     # 回了空表
    return pd.DataFrame({"period": Q, "dedt_q": 2.0, "np_q": 2.0, "rev_q": 2.0})


def balance(c):
    x = pd.DataFrame({"period": Q, "goodwill": 0.0, "equity": 20.0})
    if c == "sh600004":
        x["equity"] = np.nan                                         # 净资产这次是空的
    return x if c != "sh600003" else x.iloc[:0]


with tempfile.TemporaryDirectory() as tmp:
    ff.OUT = Path(tmp) / "f"
    ff.OUT.mkdir()
    pd.concat([fin(c, Q[:2], 1.0) for c in CODES] + [fin("sh600009", Q[:2], 9.0)]).to_parquet(ff.OUT / "fin_q.parquet", index=False)
    pd.DataFrame({"code": CODES, "pledge": [.1, .2, .3, .4], "updated": T("2026-12-01")}).to_parquet(ff.OUT / "pledge.parquet", index=False)
    pd.DataFrame({"code": ["sh600002"], "date": [Q[0]], "holders": [5.0]}).to_parquet(ff.OUT / "holders.parquet", index=False)
    old = pd.DataFrame({"code": "sh600001", "date": pd.date_range("2026-12-25", periods=100), "shares": np.arange(100.0) + 1, "mv": 1.0, "ann_date": T("2026-01-01")})
    old.to_parquet(ff.OUT / "unlock.parquet", index=False)
    ff.F.ths_income, ff.F.ths_balance = income, balance
    ff.F.ths_holder = lambda c: (pd.DataFrame({"date": [Q[1]], "holders": [7.0]}), None if c == "sh600001" else 0.0, None)
    ff.F.ths_forecast = lambda c: pd.DataFrame(columns=["ann_date", "period", "np_low", "np_high", "text"])
    ff.F.sina_unlocks = lambda a, b: old.iloc[:10].copy()           # 网站只给了 10 条
    ff.store.read_meta = lambda k: pd.DataFrame({"code": CODES})
    sys.argv = ["x", "--cache", tmp + "/c", "--workers", "2"]
    ff.main()
    d = pd.read_parquet(ff.OUT / "fin_q.parquet").set_index(["code", "period"])
    assert set(d.index.get_level_values(0)) == set(CODES) | {"sh600009"}, "丢了股票"
    assert (d.loc["sh600001"]["np_q"] == 2).all() and len(d.loc["sh600001"]) == 3
    assert (d.loc["sh600002"]["np_q"] == 1).all() and (d.loc["sh600003"]["equity"] == 10).all()
    e = d.loc["sh600004"]["equity"]
    assert e[Q[0]] == 10 and np.isnan(e[Q[2]]) and (d.loc["sh600004"]["np_q"] == 2).all()
    p = pd.read_parquet(ff.OUT / "pledge.parquet").set_index("code")["pledge"]
    assert p["sh600001"] == .1 and p["sh600002"] == .2 and p["sh600004"] == 0
    h = pd.read_parquet(ff.OUT / "holders.parquet")
    assert len(h[h.code == "sh600002"]) == 1 and len(h) == 4
    assert len(pd.read_parquet(ff.OUT / "unlock.parquet")) == 100
print("财报更新测试通过")
