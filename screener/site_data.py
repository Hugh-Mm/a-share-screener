"""生成仪表盘网页用的数据（_site_data/latest.json）。不提交到仓库，只随 GitHub Pages 发布。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import score, tape

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "_site_data"

COLS = ["code", "name", "industry", "price", "chg", "amt20", "rsi", "rsi5", "wrsi", "macd", "trend",
        "ma_dist", "oversold", "div", "vol_ratio", "ret20", "ind_rank", "rs", "score", "parts", "filt",
        "atr", "ma_w", "buy", "watch", "margin5", "flow", "prev_close",
        "rs_rank", "loss_streak", "last_dedt", "dedt_yoy", "rev_yoy", "float_mv", "gw_ratio", "unlock30",
        "pledge", "holders_chg", "holders_down", "turn", "excl", "sA", "sB", "sC", "fac"]


def _r(x, nd=2):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(x) else round(x, nd)


def write(*, now, mode, w, res, qi, fac_now, ind_map, names, mkt_series, mchg, flows,
          buy_codes, watch_codes, notes, mlabel, cfg, fund=None, extras=None, finfo=None,
          turn_codes=(), fc_codes=(), strat=None, anchor=None, jingshui=None, duli=None, paper=None, indices=None, abc=None, scores=None, new=None, frozen=None) -> Path:
    strat = strat or {}
    sets = {k: (set(b), set(wl)) for k, (b, wl) in strat.items()}

    def stag(k, c):
        b, wl = sets.get(k, (set(), set()))
        return "buy" if c in b else "watch" if c in wl else ""
    fund, extras = fund or {}, extras or {}
    finfo = finfo if finfo is not None else pd.DataFrame()
    fcfg = cfg.get("fundamental", {})

    def lastrow(k):
        x = fund.get(k)
        return x.iloc[-1] if x is not None and len(x) else pd.Series(dtype=float)
    F = {k: lastrow(k) for k in ["loss", "goodwill_bad", "small_cap", "unlock_bad", "float_mv", "unlock_ratio"]}
    pledge = extras.get("pledge", pd.Series(dtype=float))
    hchg = extras.get("holders_chg", pd.Series(dtype=float))
    hdown = extras.get("holders_down", pd.Series(dtype=bool))
    rsr = res.get("rs_rank")
    rsr = rsr.iloc[-1] if rsr is not None else pd.Series(dtype=float)
    turn_set = set(turn_codes) | set(fc_codes)
    last = w["close"].index[-1]
    codes = [c for c in w["close"].columns if c in qi.index and not np.isnan(w["close"].at[last, c])]
    L = {k: res[k].loc[last] for k in ["rsi", "wrsi", "dif", "dea", "golden", "death", "trend", "ma_w",
                                         "oversold", "div", "vol_ma", "ret20", "ind_rank", "rs_ok",
                                         "filt", "atr", "amt20"]}
    rsi5 = res["rsi"].tail(5).min()
    vol = w["volume"].loc[last]
    close_h = w["close"].loc[last]
    buy, watch = set(buy_codes), set(watch_codes)
    rows = []
    for c in codes:
        f = fac_now.get(c, np.nan)
        p = qi.at[c, "price"]
        pc = qi.at[c, "prev_close"]
        if L["golden"].get(c):
            macd = "金叉"
        elif L["death"].get(c):
            macd = "死叉"
        else:
            macd = "多头" if L["dif"].get(c, np.nan) > L["dea"].get(c, np.nan) else "空头"
        m = mchg.get(c, np.nan)
        fl = flows.get(c)
        sc = scores.loc[c] if scores is not None and c in scores.index else None
        ma_w = L["ma_w"].get(c, np.nan)
        fi = finfo.loc[c] if c in finfo.index else {}
        reasons = []
        if fcfg.get("loss_filter") and F["loss"].get(c, False):
            reasons.append("连续亏损")
        if fcfg.get("goodwill_filter") and F["goodwill_bad"].get(c, False):
            reasons.append("商誉高")
        if fcfg.get("mcap_filter") and F["small_cap"].get(c, False):
            reasons.append("市值小")
        if fcfg.get("unlock_filter") and F["unlock_bad"].get(c, False):
            reasons.append("将解禁")
        if fcfg.get("pledge_filter") and (pledge.get(c, 0) or 0) > fcfg.get("pledge_max", 0.5):
            reasons.append("高质押")
        excl = "、".join(reasons)
        rows.append([
            c, names.get(c, ""), ind_map.get(c, ""), _r(p), _r(p / pc - 1 if pc else np.nan, 4),
            _r(L["amt20"].get(c, np.nan) / 1e8, 2), _r(L["rsi"].get(c), 1), _r(rsi5.get(c), 1),
            _r(L["wrsi"].get(c), 1), macd, bool(L["trend"].get(c)),
            _r(close_h.get(c) / ma_w - 1 if ma_w else np.nan, 4), bool(L["oversold"].get(c)),
            bool(L["div"].get(c)), _r(vol.get(c) / L["vol_ma"].get(c, np.nan), 2),
            _r(L["ret20"].get(c), 4), _r(L["ind_rank"].get(c), 2), bool(L["rs_ok"].get(c)),
            None if sc is None else round(float(sc["total"])), None if sc is None else [round(float(sc[k])) for k in score.PARTS],
            bool(L["filt"].get(c)), _r(L["atr"].get(c, np.nan) / f, 3), _r(ma_w / f, 2),
            c in buy, c in watch, _r(m, 4), _r(fl / 1e4 if fl is not None else None, 0), _r(pc),
            _r(rsr.get(c), 2), _r(fi.get("loss_streak"), 0), _r(fi.get("dedt_q", np.nan) / 1e8, 2),
            _r(fi.get("dedt_yoy", np.nan) / 1e8, 2), _r(fi.get("rev_yoy"), 3),
            _r(F["float_mv"].get(c, np.nan) / 1e8, 1), _r(fi.get("gw_ratio"), 3), _r(F["unlock_ratio"].get(c), 3),
            _r(pledge.get(c), 3), _r(hchg.get(c), 4), bool(hdown.get(c, False)), c in turn_set, excl,
            stag("A", c), stag("B", c), stag("C", c), _r(f, 5),
        ])

    # 今天停牌的：不在上面的表里，但持有的人要看到价格（停牌前的），否则会按成本价算市值
    have, halt = set(codes), []
    if len(codes) > 1000:                                   # 开盘前全市场都没有成交，那不是停牌
        x = qi[(qi["volume"] <= 0) & (qi["prev_close"] > 0)]
        halt = [{"code": c, "name": names.get(c, ""), "industry": ind_map.get(c, ""), "price": _r(pc), "prev_close": _r(pc), "chg": 0, "fac": _r(fac_now[c], 5), "halt": True}
                for c, pc in x["prev_close"].items() if c not in have and c in fac_now.index]

    # 行业强度：各行业 20 日涨幅中位数
    df = pd.DataFrame(rows, columns=COLS)
    ind = (df[df["industry"] != ""].groupby("industry")["ret20"].agg(["median", "count"])
           .sort_values("median", ascending=False))
    industries = [{"name": k, "ret20": _r(v["median"], 4), "n": int(v["count"])} for k, v in ind.iterrows()]

    turns = []
    ft = extras.get("forecast_turn", pd.DataFrame())
    for c in sorted(turn_set):
        fi = finfo.loc[c] if c in finfo.index else {}
        t = {"code": c, "src": [], "period": None, "dedt": None, "prior": None, "rev_yoy": None,
             "fc_period": None, "fc_low": None, "fc_high": None, "fc_ann": None}
        if c in turn_codes:
            t["src"].append("财报")
            t.update(period=str(pd.Timestamp(fi["period"]).date()), dedt=_r(fi["dedt_q"] / 1e8, 2),
                     prior=_r(fi["prior_losses"], 0), rev_yoy=_r(fi["rev_yoy"], 3))
        if c in fc_codes and not ft.empty:
            x = ft[ft["code"] == c].sort_values("ann_date").iloc[-1]
            t["src"].append("预告")
            t.update(fc_period=str(x["period"].date()), fc_low=_r(x["np_low"] / 1e8, 2),
                     fc_high=_r(x["np_high"] / 1e8, 2), fc_ann=str(x["ann_date"].date()))
        t["src"] = "+".join(t["src"])
        turns.append(t)

    ms = mkt_series.tail(500)
    market = {
        "close": _r(ms["close"].iloc[-1]), "ma_w": _r(ms["ma_w"].iloc[-1]), "ok": bool(ms["ok"].iloc[-1]),
        "series": [[d.strftime("%Y-%m-%d"), _r(r["close"]), _r(r["ma_w"])] for d, r in ms.iterrows()],
        "indices": indices or [],
    }
    out = {
        "time": now.strftime("%Y-%m-%d %H:%M"), "mode": mode, "date": last.strftime("%Y-%m-%d"),
        "market": market, "industries": industries, "notes": notes, "margin_label": mlabel,
        "atr_mult": cfg["exit"]["atr_mult"], "cfg": {"oversold": cfg["daily"]["oversold"],
                                                       "vol_ratio": cfg["daily"]["vol_ratio"],
                                                       "weekly_rsi_overbought": cfg["exit"]["weekly_rsi_overbought"],
                                                       "time_stop_days": cfg["exit"]["time_stop_days"],
                                                       "time_stop_atr": cfg["exit"]["time_stop_atr"]},
        "cols": COLS, "rows": rows, "halt": halt, "turns": turns, "anchor": anchor, "jingshui": jingshui, "duli": duli, "paper": paper, "new": new, "freeze": frozen, "tape": tape.months(),
        "abc": {k: {**{x: v[x] for x in ("market_ok", "n_form", "n_cand")}, "rows": [
            {"code": r["code"], "rank": r["rank"], "vol": _r(r["vol"], 5), "turnover": _r(r["turnover"], 5), "pb": _r(r["pb"], 2),
             "float_mv": _r(r["float_mv"] / 1e8, 1)} for r in v["rows"]]} for k, v in (abc or {}).items()},
        "fund_cfg": {k: fcfg.get(k) for k in ["loss_filter", "loss_quarters", "goodwill_filter", "goodwill_max",
                                               "mcap_filter", "min_float_mv", "unlock_filter", "unlock_max_ratio",
                                               "pledge_filter", "pledge_max"]},
        "rs_rank_min": cfg.get("strength", {}).get("rs_rank_min", 0), "setup": cfg["daily"].get("setup", "rsi"),
        "strategies": {k: {"name": v["name"], "exit": v["exit"],
                           **{p: v[p] for p in v if p not in ("name", "exit")}}
                       for k, v in cfg.get("strategies", {}).items() if v.get("live", True) is not False},
    }
    OUT.mkdir(exist_ok=True)
    p = OUT / "latest.json"
    p.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return p
