"""压舱石：低换手组合。

120 日平均换手率从低到高给全市场排名，等权持有 3 只，跌出前 9 名才换，每 4 周的周五收盘调仓，下一交易日开盘执行。
股票池：非 ST、上市满 60 天、20 日均成交额 ≥ 3000 万、流通市值 ≥ 10 亿、30 天内无大额解禁、不连亏 2 季、近 4 季盈利。
2026-12-22 换成回测收益最高的方案（scripts/best_grid.py anchor）：年化约 17.1%（换起始周为 13.2% ~ 17.1%），最大回撤约 -22%，见 reports/best_grid.md。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import fundpanel, store

DIR = store.DATA / "portfolio"
STATE = DIR / "anchor.json"
HIST = DIR / "anchor_history.csv"
STATE_SMALL = DIR / "anchor_small.json"
HIST_SMALL = DIR / "anchor_small_history.csv"


def scores(w: dict, qfq_close: pd.DataFrame, fund: dict, amt20: pd.DataFrame, names: pd.Series, cfg: dict) -> pd.Series:
    """最后一天的排名（1 = 换手率最低）。只含股票池内的股票，按名次排序。"""
    A = cfg["anchor"]
    c, v = w["close"], w["volume"]
    codes = c.columns
    fmv = fund.get("float_mv")
    amount = v * 100 * qfq_close
    turn = (amount / fmv).rolling(A["window"], min_periods=max(3, A["window"] // 2)).mean()
    last = c.index[-1]
    nm = names.reindex(codes).fillna("")
    ok = (c.notna().cumsum().loc[last] >= 60) & c.loc[last].notna() \
        & ~(nm.str.upper().str.contains("ST") | nm.str.contains("退")) \
        & (amt20.loc[last] >= A["min_amount"]) & (fmv.loc[last] >= A["min_float_mv"])
    if "unlock_bad" in fund:
        ok &= ~fund["unlock_bad"].loc[last].fillna(False).astype(bool)
    if "loss_streak" in fund:
        ok &= ~(fund["loss_streak"].loc[last] >= A["loss_quarters"]).fillna(False)
        if A.get("need_profit"):
            ok &= ~fundpanel.lossy_now(codes, fund, A["loss_quarters"])
    t = turn.loc[last].where(ok).dropna()
    rank = t.rank(method="first").sort_values()
    return pd.DataFrame({"rank": rank.astype(int), "turnover": t.reindex(rank.index)})


def load_state(path: Path = STATE) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"holdings": [], "last_rebalance": None, "buys": [], "sells": []}


def should_rebalance(state: dict, today: pd.Timestamp, cfg: dict) -> bool:
    A = cfg["anchor"]
    if not state.get("last_rebalance"):
        return True
    last = pd.Timestamp(state["last_rebalance"])
    if last >= today:
        return False
    gap = (today - last).days
    near = 7 * A.get("every_weeks", 1) - 4              # 每 N 周：离上次满 N 周的那个周五（上次可能在周中，放宽 4 天）
    return (today.weekday() == A["rebalance_weekday"] and gap >= near) or gap >= A["max_gap_days"]


def rebalance(state: dict, ranks: pd.DataFrame, today: pd.Timestamp, prices: pd.Series, names: pd.Series,
              cfg: dict, small: bool = False) -> dict:
    """small=True：小资金版（anchor.small 的持有只数和保留名次），状态写到 anchor_small.json。"""
    A = dict(cfg["anchor"], **(cfg["anchor"].get("small", {}) if small else {}))
    state_path, hist_path = (STATE_SMALL, HIST_SMALL) if small else (STATE, HIST)
    held = {h["code"]: h for h in state.get("holdings", [])}
    keep_zone = set(ranks.index[: A["keep_rank"]])
    keep = [c for c in held if c in keep_zone]
    sells = [c for c in held if c not in keep_zone]
    buys = []
    for c in ranks.index:
        if len(keep) + len(buys) >= A["hold"]:
            break
        if c not in held:
            buys.append(c)
    d = today.strftime("%Y-%m-%d")
    holdings = [held[c] for c in keep] + [{"code": c, "since": d, "entry_price": float(prices.get(c, np.nan))}
                                          for c in buys]
    new = {"name": A["name"], "holdings": holdings, "last_rebalance": d,
           "buys": buys, "sells": [{"code": c, "since": held[c]["since"], "entry_price": held[c]["entry_price"]}
                                   for c in sells]}
    DIR.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [{"date": d, "action": "买入", "code": c, "name": names.get(c, ""), "price": prices.get(c, np.nan)}
            for c in buys] + \
           [{"date": d, "action": "卖出", "code": c, "name": names.get(c, ""), "price": prices.get(c, np.nan)}
            for c in sells]
    if rows:
        old = pd.read_csv(hist_path) if hist_path.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(hist_path, index=False, encoding="utf-8-sig")
    return new


def history(path: Path = HIST) -> list[dict]:
    if not path.exists():
        return []
    h = pd.read_csv(path)
    return h.tail(200).to_dict("records")
