"""A / B / C 和原规则也用修正后的数据跑（含退市股、不按现在的名字排除 ST、用当时的股本），并放到没见过的年份去考。规则原样不动。

    python scripts/oos_abc.py full         # 重写 reports/backtest.json、.md（网页"回测"页）
    python scripts/oos_abc.py old|pre      # 没见过的年份，结果放缓存目录，不动网页
数据来自 oos_test.py（build、prep 跑过）。另存每天的买入名单 DIR/<段>/abc.pkl，给 capital_tiers.py 用。
"""
from __future__ import annotations

import shutil
import sys

import numpy as np
import pandas as pd

import backtest as bt
import oos_test
from oos_fetch import DIR, dead_codes
from screener import abc_rules, fundpanel, store, strategy


def main(kind):
    oos_test.point(kind)
    if kind in oos_test.HALVES:
        oos_test.sa.TRAIN, oos_test.sa.VALID = oos_test.HALVES[kind]
    st = pd.read_pickle(DIR / kind / "st.pkl")
    K = pd.read_pickle(DIR / kind / "best.pkl")
    days, codes_ = K["D"]["dates"], list(K["codes"])
    del K
    comp0, prep0, fac0 = strategy.compute, bt.prepare, abc_rules.factors

    def compute(w, **k):
        r = comp0(w, **k)
        ok = pd.DataFrame(~st, index=days, columns=codes_).reindex(index=w["close"].index, columns=w["close"].columns).fillna(True).values.astype(bool)
        for x in ("filt", "base_filt", "buy", "watch", *[q for q in r if q.startswith(("buy_", "watch_"))]):
            r[x] = r[x] & ok
        return r

    def prepare(*a, **k):
        x = prep0(*a, **k)
        w, n, dead = {q: v.copy() for q, v in x["w"].items()}, len(x["dates"]), set(dead_codes())
        for c in [c for c in x["codes"] if c in dead]:                    # 退市后还没卖掉的：按最后价格卖得出去；没有成交量，所以不会再出信号
            i = w["close"].columns.get_loc(c)
            v = np.flatnonzero(w["close"].iloc[:, i].notna().values)
            if len(v) and v[-1] < n - 1:
                e, px = min(n, v[-1] + 71), w["close"].iat[v[-1], i]
                for q, m in (("open", 1), ("high", 1.001), ("low", 1), ("close", 1)):
                    w[q].iloc[v[-1] + 1:e, i] = px * m
        x["w"] = w
        return x

    def factors(w, qfq, fund, live=False):
        F = fac0(w, qfq, fund, live)
        fin = fundpanel._read("fin_q").dropna(subset=["equity"]).sort_values(["code", "period"]).copy()
        fin["avail"] = fin["period"].map(fundpanel.avail_date)
        c = w["close"].columns
        eq = fundpanel._asof_wide(fin, "equity", w["close"].index, list(c))              # 已按当时的股本修正过，要配"前复权价 × 现在的总股本"用
        F["pb"] = qfq * store.read_meta("shares").set_index("code")["total_shares"].reindex(c).values / eq.where(eq > 0)
        return F
    strategy.compute, bt.prepare, abc_rules.factors = compute, prepare, factors
    root = bt.ROOT
    if kind != "full":
        bt.ROOT = DIR / kind / "rep"
        (bt.ROOT / "reports").mkdir(parents=True, exist_ok=True)
        shutil.copy(root / "config.yaml", bt.ROOT / "config.yaml")
    sys.argv = ["backtest.py", "--start", oos_test.SPAN[kind][2]]
    import legacy_abc  # noqa: F401
    bt.main()
    G, cfg, out = bt.G, bt.yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8")), {}
    for k in abc_rules.KEYS:
        rule = abc_rules.rule_of(cfg, k)
        form = bt.form_of(k, tuple(bt.OFF[x] for x in cfg["strategies"][k].get("skip") or []))
        B, r = abc_rules.buys(form, rule, G["X"]), abc_rules.select(form, rule, G["X"])[1]
        out[k] = {int(t): np.flatnonzero(B[t])[np.argsort(r[t, np.flatnonzero(B[t])], kind="stable")] for t in np.flatnonzero(B.any(1)) if t >= G["start_i"]}
    pd.to_pickle(out, DIR / kind / "abc.pkl")
    if kind == "full":                                                     # 说明文字改成现在的口径
        f = root / "reports" / "backtest.md"
        t = f.read_text(encoding="utf-8")
        f.write_text(t.replace("股票池不含已退市股，结果偏乐观。", "股票池含 2017 年以来退市的股票；ST 按当时的价格推断，不用现在的名字；市净率用当时的股本。"), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
