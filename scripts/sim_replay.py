"""导出一段回放，给 scripts/test_sim.js 核对：网页按任意金额重算（site/sim.js）和 screener/paper.py 是否每天都一致。

    python scripts/sim_replay.py /tmp/sim.json && node scripts/test_sim.js /tmp/sim.json
股价、涨跌停、停牌、除权是真实的，信号是随机造的。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from screener import paper, sources, store, strategy, tape  # noqa: E402


def main():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    w = strategy.to_wide(store.load_daily("2025-07-01"))
    dates = w["close"].index
    cur = store.read_meta("factors").set_index("code")["factor"]
    codes = list(np.random.default_rng(11).choice([c for c in w["close"].columns if c in cur.index], 400, replace=False))
    w = {k: v[codes] for k, v in w.items()}
    F = store.hist_wide("factor", dates, codes).fillna(cur.reindex(codes))
    lim = np.array([sources.limit_pct(c, "") for c in codes])
    ix = store.read_meta("index").set_index("date")["close"].astype(float)
    ix.index = pd.to_datetime(ix.index)
    names, ind = pd.Series({c: c for c in codes}), pd.Series({c: "" for c in codes})
    cf, st, an = w["close"].ffill(), {"books": {}, "settled": None, "decided": None}, codes[:3]
    T = {"names": {}, "fac": {}, "days": []}
    for i, d in enumerate(dates[60:]):
        t, day = 60 + i, f"{d:%Y-%m-%d}"
        f, pv = F.iloc[t], cf.iloc[t - 1] / F.iloc[t]
        qi = pd.DataFrame({"price": w["close"].iloc[t] / f, "open": w["open"].iloc[t] / f, "high": w["high"].iloc[t] / f, "volume": w["volume"].iloc[t].fillna(0),
                           "prev_close": pv, "limit_up": (pv * (1 + lim)).round(2), "limit_down": (pv * (1 - lim)).round(2)})      # 涨跌停价到分，和真实行情一样
        r = np.random.default_rng(1000 + i)
        live = [c for c in codes if np.isfinite(qi.at[c, "price"])]
        pick = lambda n: [str(c) for c in r.choice(live, n, replace=False)]  # noqa: E731
        if i % 20 == 0:
            an = an[1:] + [next(c for c in live[i % 50:] if c not in an)]
        strong = (i // 40) % 2 == 0
        lists = {"jingshui": pick(4) if i % 3 == 0 else [], "duli": pick(20) if i % 17 == 5 else [], **{k: pick(6) if strong else [] for k in "ABC"}}
        if i % 20 == 0 and i != 80:                                 # 简单做法：每 20 天换一次排名；第 80 天故意给空名单，检查不会清仓
            sp = [str(c) for c in np.random.default_rng(i // 40).permutation(live)[: 60 - i % 7]][(i // 20) % 2 * 9:]
        al = {"anchor": [] if i == 95 else list(an), "simple": [] if i == 80 else sp}              # 第 95 天压舱石名单取不到：不能清仓
        idx = float(ix[ix.index <= d].iloc[-1])
        ctx = {"close": w["close"].iloc[: t + 1], "idx": ix[ix.index <= d], "ind_map": ind, "names": names, "forecast": None, "trade_days": dates}
        paper.ensure_books(st, cfg, day, idx)
        paper.settle(st, day, qi, f, cfg, ctx)
        paper.decide(st, day, lists, al, qi, f, cfg, ctx)
        T["days"].append(tape.entry(day, t + 1, idx, tape.signals(lists, al), codes, qi, nd=12))
        for c in codes:
            h = T["fac"].setdefault(c, [])
            if not h or h[-1][1] != float(f[c]):
                h.append([day, float(f[c])])
    out = {"tape": T, "plan": paper.plan_cfg(cfg), "books": {}, "combos": {}, "caps": {"big": cfg["paper"]["capital"], "small": cfg["paper"]["small"]["capital"]}}
    for k, b in st["books"].items():
        out["books"][k] = {"nav": b["nav"], "cash": b["cash"], "fees": b.get("fees", 0), "pos": [[p["code"], p["shares"]] for p in b["positions"]], "n": len(b["closed"]), "pnl": sum(x["pnl"] for x in b["closed"]),
                           "buys": [o["code"] for o in b["pending_buys"]], "sells": [o["code"] for o in b["pending_sells"]], "skipped": len(b["skipped"])}
    for k, x in st["combos"].items():
        out["combos"][k] = {"nav": x["nav"], "transfers": len(x["transfers"])}
    Path(sys.argv[1]).write_text(json.dumps(paper.clean(out)), encoding="utf-8")
    print("已导出", len(T["days"]), "天，账户", len(out["books"]), "个")


if __name__ == "__main__":
    main()
