"""用真实行情回放一段时间，导出给 scripts/test_plan.js 逐日对照：网页"持仓"页算出来的买卖，和 2 万元三策略组合纸上账户是否一致。

    python scripts/plan_replay.py /tmp/replay.json && node scripts/test_plan.js /tmp/replay.json
信号是随机造的（只为了覆盖各种情况：涨跌停、停牌、除权、买不起、没权限、调仓），股价是真实的。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from screener import paper, sources, store, strategy  # noqa: E402


def main():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    w = strategy.to_wide(store.load_daily("2025-07-01"))
    dates = w["close"].index
    cur = store.read_meta("factors").set_index("code")["factor"]
    codes = list(np.random.default_rng(5).choice([c for c in w["close"].columns if c in cur.index], 500, replace=False))
    w = {k: v[codes] for k, v in w.items()}
    F = store.hist_wide("factor", dates, codes).fillna(cur.reindex(codes))
    lim = np.array([sources.limit_pct(c, "") for c in codes])
    ix = store.read_meta("index").set_index("date")["close"].astype(float)
    ix.index = pd.to_datetime(ix.index)
    st, days = {"books": {}, "settled": None, "decided": None}, []
    names = pd.Series({c: c for c in codes})
    ind = pd.Series({c: "" for c in codes})
    an = codes[:3]
    cf = w["close"].ffill()
    for i, d in enumerate(dates[60:]):
        t, day = 60 + i, f"{d:%Y-%m-%d}"
        f = F.iloc[t]
        pv = cf.iloc[t - 1] / f
        qi = pd.DataFrame({"price": w["close"].iloc[t] / f, "open": w["open"].iloc[t] / f, "high": w["high"].iloc[t] / f, "volume": w["volume"].iloc[t].fillna(0),
                           "prev_close": pv, "limit_up": pv * (1 + lim), "limit_down": pv * (1 - lim)})
        r = np.random.default_rng(i)
        live = [c for c in codes if np.isfinite(qi.at[c, "price"])]
        a, b = list(r.choice(live, 6, replace=False)), list(r.choice(live, 20, replace=False))
        js = [c for c in a if c not in an][: 4 if i % 3 == 0 else 0]
        dl = [c for c in b if c not in an and c not in js] if i % 17 == 5 else []
        held = {p["code"] for k, x in st["books"].items() if k.startswith("S.MX.") for p in x["positions"]}
        js, dl = [c for c in js if c not in held], [c for c in dl if c not in held]          # 网页同一只股票只买一份，这里避开重复
        if i % 20 == 0:
            an = an[1:] + [next(c for c in live[i % 50:] if c not in an and c not in held and c not in js and c not in dl)]
        ctx = {"close": w["close"].iloc[: t + 1], "idx": ix[ix.index <= d], "ind_map": ind, "names": names, "forecast": None, "trade_days": dates}
        lists, al = {"jingshui": js, "duli": dl, "A": [], "B": [], "C": []}, {"anchor": list(an)}
        paper.ensure_books(st, cfg, day, 1.0)
        paper.settle(st, day, qi, f, cfg, ctx)
        paper.remember(st, day, lists, al)
        paper.decide(st, day, lists, al, qi, f, cfg, ctx)
        sub = {k: st["books"][f"S.MX.{k}"] for k in ("JS", "DL", "AN")}
        need = set(js + dl + an + [p["code"] for x in sub.values() for p in x["positions"]]) | (set(days[-1]["px"]) if days else set())
        num = lambda x: None if not np.isfinite(x) else round(float(x), 6)  # noqa: E731
        last = qi["price"].fillna(cf.iloc[t] / f)
        days.append({"day": day, "last": {k: st["last"][k] for k in ("JS", "DL", "AN")}, "held": [k + p["code"] for k, x in sub.items() for p in x["positions"]],
                     "books": {k: {"cash": x["cash"], "pos": [[p["code"], p["buy_open"], p["shares"], p["buy_date"], p["buy_fac"], p["cost"] - p["shares"] * p["buy_open"]] for p in x["positions"]],
                                   "sell": [o["code"] for o in x["pending_sells"]], "buy": [o["code"] for o in x["pending_buys"] if not o["backup"]]} for k, x in sub.items()},
                     "px": {c: [num(qi.at[c, "open"]), num(last[c]), num(pv[c]), num(f[c]), num(qi.at[c, "volume"]), num(qi.at[c, "limit_up"]), num(qi.at[c, "limit_down"]), num(qi.at[c, "high"])] for c in need}})
    out = {"capital": cfg["paper"]["small"]["capital"], "plan": paper.plan_cfg(cfg), "dates": [f"{d:%Y-%m-%d}" for d in dates], "days": days,
           "final": st["combos"]["S.MX"]["nav"][-1][1] * cfg["paper"]["small"]["capital"]}
    Path(sys.argv[1]).write_text(json.dumps(out), encoding="utf-8")
    print("已导出", len(days), "天")


if __name__ == "__main__":
    main()
