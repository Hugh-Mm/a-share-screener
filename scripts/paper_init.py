"""用仓库里已保存的最近一个交易日收盘数据，初始化纸上交易账户。

第一次运行：建立 config.paper 里的全部账户。以后在 config 里新加账户时再运行：只补建新账户（已有账户不动）。
做的事和每天收盘那次运行一样：算出当天各池子的信号，定下"第二天开盘买入"的单子；
压舱石小资金版还没有状态时，也按这一天的排名建好。之后由 scripts/run.py 每天收盘结算。

    python scripts/paper_init.py
    python scripts/paper_init.py --simple-from 2026-12-22     # 简单做法：从指定那天收盘起步（和别的账户同一天，才好并排比），
                                                              # 之后的每个交易日用当天真实的开盘价、收盘价补算；每日记录也补上名单和价格
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from screener import abc_rules, anchor, duli, fundpanel, jingshui, paper, simple, sources, store, strategy, tape  # noqa: E402


def backfill_simple(day0: str) -> int:
    """简单做法从 day0 收盘起步，补算到账户最后结算的那天。规则是机械的，没有需要挑选的地方。"""
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    st = paper.load()
    keys = [k for k, b in paper.books_cfg(cfg).items() if b["source"] == "simple"]
    if any(k in st["books"] for k in keys):
        print("简单做法的账户已经有了，跳过。")
        return 0
    end = pd.Timestamp(st["settled"])
    w = strategy.to_wide(store.load_daily(end - pd.Timedelta(days=620)).query("date <= @end"))
    codes, dates = list(w["close"].columns), w["close"].index
    names = store.read_meta("universe").set_index("code")["name"].reindex(codes).fillna("")
    cur = store.read_meta("factors").set_index("code")["factor"].reindex(codes)
    F = store.hist_wide("factor", dates, codes).fillna(cur)
    near = (F / cur - 1).abs() <= 0.0031                     # 历史台阶本身有 0.3% 的误差：和现在的因子差这么一点，就是没除权，用准的
    F = F.where(~near, cur, axis=1)
    idx = store.read_meta("index").set_index("date")["close"].astype(float)
    idx.index = pd.to_datetime(idx.index)
    ind_map = store.read_meta("industry").drop_duplicates("code").set_index("code")["industry"]
    lim = pd.Series([sources.limit_pct(c, names.get(c, "")) for c in codes], index=codes)
    i0 = dates.get_loc(pd.Timestamp(day0))
    # 用 day0 当天能看到的数据排名
    v = {k: x.iloc[: i0 + 1] for k, x in w.items()}
    qfq = v["close"] / cur.values
    fund = fundpanel.build(v["close"].index, codes, qfq, cfg, live=True)
    amt20 = (v["volume"] * 100 * qfq).rolling(20, min_periods=10).mean()
    pl = jingshui.pool(v, qfq, fund, {"amt20": amt20}, names, cfg)
    sp = simple.update({"last_rebalance": None, "list": []}, dates[i0], pl, fund, cfg)
    print(f"{day0} 排名：股票池 {len(pl)} 只，前 20 名", [names[c] for c in sp["list"][:20]])
    new = {"books": {}, "combos": {}, "settled": day0, "decided": None}
    cfg1 = {**cfg, "paper": {**cfg["paper"], "combos": {}, "small": {**cfg["paper"]["small"], "combos": {}, "books": ["SP"]}, "books": {"SP": cfg["paper"]["books"]["SP"]}}}
    al, px = {"simple": sp["list"]}, {}
    for t in range(i0, len(dates)):
        day, f = f"{dates[t]:%Y-%m-%d}", F.iloc[t]
        pv = w["close"].iloc[:t].ffill().iloc[-1] / f
        qi = pd.DataFrame({"price": w["close"].iloc[t] / f, "open": w["open"].iloc[t] / f, "high": w["high"].iloc[t] / f, "volume": w["volume"].iloc[t].fillna(0),
                           "prev_close": pv, "limit_up": (pv * (1 + lim)).round(2), "limit_down": (pv * (1 - lim)).round(2)})
        ctx = {"close": w["close"].iloc[: t + 1], "idx": idx[idx.index <= dates[t]], "ind_map": ind_map, "names": names, "forecast": fundpanel._read("forecast"), "trade_days": dates}
        if t == i0:
            paper.ensure_books(new, cfg1, day, float(idx.loc[dates[t]]))
        else:
            paper.settle(new, day, qi, f, cfg1, ctx)
        paper.decide(new, day, {}, al, qi, f, cfg1, ctx)
        px[day] = (qi, f)
    st["books"].update(new["books"])
    paper.save(st)
    for m in tape.months():                                  # 每日记录补上名单和这些股票的价格
        p = tape.DIR / f"{m}.json"
        book = json.loads(p.read_text(encoding="utf-8"))
        for x in book["days"]:
            if x["d"] < day0 or x["d"] not in px:
                continue
            qi, f = px[x["d"]]
            x["sig"]["SP"] = sp["list"]
            for c in sp["list"]:
                q = tape.row(qi.loc[c])
                if q and c not in x["px"]:
                    x["px"][c] = q
                h, fv = book["fac"].setdefault(c, []), round(float(f[c]), 8)
                if (not h or h[-1][1] != fv) and (not h or h[-1][0] < x["d"]):
                    h.append([x["d"], fv])
                book["names"][c] = names[c]
        p.write_text(json.dumps(book, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for k in keys:
        b = st["books"][k]
        print(k, b["name"], f"资金 {b['capital']:.0f}，持有 {len(b['positions'])} 只，现金 {b['cash']:.0f}，净值 {b['nav']}")
        print("   ", [(p["name"], p["shares"], round(p["buy_open"], 2)) for p in b["positions"]], "没成交", [(x["name"], x["why"]) for x in b["skipped"]], "明天买", [o["name"] for o in b["pending_buys"]])
    return 0


def main() -> int:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    st = paper.load()
    missing = [k for k in paper.books_cfg(cfg) if k not in st.get("books", {})]
    if not missing:
        print("所有账户都已经建好，跳过。")
        return 0
    first = not st.get("books")
    factors = store.read_meta("factors").set_index("code")
    last_day = pd.to_datetime(factors["last_date"]).max()
    df = store.load_daily(last_day - pd.Timedelta(days=620))
    df = df[df["date"] <= last_day]
    w = strategy.to_wide(df)
    codes = list(w["close"].columns)
    fac = factors["factor"].reindex(codes)
    uni = store.read_meta("universe").set_index("code")["name"]
    names = uni.reindex(codes).fillna("")
    idx = store.read_meta("index").set_index("date")["close"].astype(float)
    idx.index = pd.to_datetime(idx.index)
    idx = idx[idx.index <= last_day]
    industry = store.read_meta("industry")
    ind_map = industry.set_index("code")["industry"]
    cf = w["close"].ffill()
    ind_rank = strategy.industry_rank((cf / cf.shift(20) - 1).tail(3), ind_map)
    qfq = w["close"] / fac.values
    fund = fundpanel.build(w["close"].index, codes, qfq, cfg, live=True)
    extras = fundpanel.live_extras(codes, cfg)
    rsr = strategy.rs_rank(w["close"], cfg.get("strength", {}).get("rs_days", 120))
    res = strategy.compute(w, names=names, factor=fac, idx_close=idx, cfg=cfg, ind_rank=ind_rank, rs_rank=rsr, fund=fund)
    last = w["close"].index[-1]
    day = f"{last:%Y-%m-%d}"
    fcfg = cfg["fundamental"]
    pledge = extras.get("pledge", pd.Series(dtype=float))
    bad = set(pledge[pledge > fcfg.get("pledge_max", 0.5)].index) if fcfg.get("pledge_filter") and not pledge.empty else set()

    # 当天收盘的"行情"（不复权）
    raw = lambda k: w[k].loc[last] / fac  # noqa: E731
    prev = w["close"].iloc[-2] / fac
    lim = pd.Series([sources.limit_pct(c, names.get(c, "")) for c in codes], index=codes)
    qi = pd.DataFrame({"price": raw("close"), "open": raw("open"), "high": raw("high"), "volume": w["volume"].loc[last],
                       "prev_close": prev, "limit_up": prev * (1 + lim), "limit_down": prev * (1 - lim)})

    pl = jingshui.pool(w, qfq, fund, res, names, cfg)
    js_buy, _ = jingshui.signals(res, pl, cfg, exclude=bad)
    dl = duli.scan(w, qfq, fund, names, pl.index[pl["in_pool"]], ind_map, cfg)
    print(f"独立思考：跌停 {dl['ndt']} 家 / 需要 {dl['need']} 家，候选 {len(dl['cand'])} 只")
    lists = {"jingshui": js_buy, "duli": dl["order"] if dl["signal"] else []}
    lists.update({k: v["buy"] for k, v in abc_rules.today(res, abc_rules.factors(w, qfq, fund, live=True), idx, cfg, exclude=bad).items()})
    ctx = {"close": w["close"], "idx": idx, "ind_map": ind_map, "names": names,
           "forecast": fundpanel._read("forecast"), "trade_days": w["close"].index}
    if cfg["anchor"].get("small") and not anchor.load_state(anchor.STATE_SMALL).get("last_rebalance"):
        ranks = anchor.scores(w, qfq, fund, res["amt20"], names, cfg)
        anchor.rebalance(anchor.load_state(anchor.STATE_SMALL), ranks, last, qi["price"], names, cfg, small=True)
        print("压舱石小资金版已按", day, "排名建好")
    if not anchor.load_state().get("last_rebalance"):
        anchor.rebalance(anchor.load_state(), anchor.scores(w, qfq, fund, res["amt20"], names, cfg), last, qi["price"], names, cfg)
        print("压舱石已按", day, "排名建好：", [names.get(h["code"], "") for h in anchor.load_state()["holdings"]])
    anchor_lists = {"anchor": [h["code"] for h in anchor.load_state().get("holdings", [])],
                    "anchor_small": [h["code"] for h in anchor.load_state(anchor.STATE_SMALL).get("holdings", [])]}
    paper.ensure_books(st, cfg, day, float(idx.iloc[-1]))
    if first:
        st["settled"] = day
        paper.decide(st, day, lists, anchor_lists, qi, fac, cfg, ctx)
    else:
        paper.decide(st, day, lists, anchor_lists, qi, fac, cfg, ctx, only=missing)
    paper.save(st)
    for k, b in st["books"].items():
        if not first and k not in missing:
            continue
        print(b["name"], "明天开盘买入：", [f"{o['code']} {o['name']}" for o in b["pending_buys"]])
    print("静水回踩因子池", int(pl["in_pool"].sum()), "只；信号", js_buy)
    return 0


if __name__ == "__main__":
    sys.exit(backfill_simple(sys.argv[2]) if sys.argv[1:2] == ["--simple-from"] else main())
