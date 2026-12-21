"""生成仪表盘网页用的数据（_site_data/latest.json）。不提交到仓库，只随 GitHub Pages 发布。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "_site_data"

COLS = ["code", "name", "industry", "price", "chg", "amt20", "rsi", "rsi5", "wrsi", "macd", "trend",
        "ma_dist", "oversold", "div", "vol_ratio", "ret20", "ind_rank", "rs", "score", "filt",
        "atr", "ma_w", "buy", "watch", "margin5", "flow", "prev_close"]


def _r(x, nd=2):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(x) else round(x, nd)


def write(*, now, mode, w, res, qi, fac_now, ind_map, names, mkt_series, mchg, flows,
          buy_codes, watch_codes, notes, mlabel, cfg) -> Path:
    last = w["close"].index[-1]
    codes = [c for c in w["close"].columns if c in qi.index and not np.isnan(w["close"].at[last, c])]
    L = {k: res[k].loc[last] for k in ["rsi", "wrsi", "dif", "dea", "golden", "death", "trend", "ma_w",
                                         "oversold", "div", "vol_ma", "ret20", "ind_rank", "rs_ok", "score",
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
        score = int(L["score"].get(c, 0) or 0)
        if c in buy:
            score += int(m > 0 if np.isfinite(m) else 0) + int((fl or 0) > 0)
        ma_w = L["ma_w"].get(c, np.nan)
        rows.append([
            c, names.get(c, ""), ind_map.get(c, ""), _r(p), _r(p / pc - 1 if pc else np.nan, 4),
            _r(L["amt20"].get(c, np.nan) / 1e8, 2), _r(L["rsi"].get(c), 1), _r(rsi5.get(c), 1),
            _r(L["wrsi"].get(c), 1), macd, bool(L["trend"].get(c)),
            _r(close_h.get(c) / ma_w - 1 if ma_w else np.nan, 4), bool(L["oversold"].get(c)),
            bool(L["div"].get(c)), _r(vol.get(c) / L["vol_ma"].get(c, np.nan), 2),
            _r(L["ret20"].get(c), 4), _r(L["ind_rank"].get(c), 2), bool(L["rs_ok"].get(c)), score,
            bool(L["filt"].get(c)), _r(L["atr"].get(c, np.nan) / f, 3), _r(ma_w / f, 2),
            c in buy, c in watch, _r(m, 4), _r(fl / 1e4 if fl is not None else None, 0), _r(pc),
        ])

    # 行业强度：各行业 20 日涨幅中位数
    df = pd.DataFrame(rows, columns=COLS)
    ind = (df[df["industry"] != ""].groupby("industry")["ret20"].agg(["median", "count"])
           .sort_values("median", ascending=False))
    industries = [{"name": k, "ret20": _r(v["median"], 4), "n": int(v["count"])} for k, v in ind.iterrows()]

    ms = mkt_series.tail(500)
    market = {
        "close": _r(ms["close"].iloc[-1]), "ma_w": _r(ms["ma_w"].iloc[-1]), "ok": bool(ms["ok"].iloc[-1]),
        "series": [[d.strftime("%Y-%m-%d"), _r(r["close"]), _r(r["ma_w"])] for d, r in ms.iterrows()],
    }
    out = {
        "time": now.strftime("%Y-%m-%d %H:%M"), "mode": mode, "date": last.strftime("%Y-%m-%d"),
        "market": market, "industries": industries, "notes": notes, "margin_label": mlabel,
        "atr_mult": cfg["exit"]["atr_mult"], "cfg": {"oversold": cfg["daily"]["oversold"],
                                                       "vol_ratio": cfg["daily"]["vol_ratio"],
                                                       "weekly_rsi_overbought": cfg["exit"]["weekly_rsi_overbought"],
                                                       "time_stop_days": cfg["exit"]["time_stop_days"],
                                                       "time_stop_atr": cfg["exit"]["time_stop_atr"]},
        "cols": COLS, "rows": rows,
    }
    OUT.mkdir(exist_ok=True)
    p = OUT / "latest.json"
    p.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return p
