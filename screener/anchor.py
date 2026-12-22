"""压舱石（低换手蓝筹组合）：每周五收盘按 20 日换手率打分调仓，等权持有 20 只。

股票池：非 ST、上市满 60 天、20 日均成交额 ≥ 3000 万、流通市值 ≥ 10 亿、30 天内无大额解禁、非连续 4 季扣非亏损。
调仓：已持有且仍在前 40 名的继续拿；跌出前 40 的卖出；空位由排名最高、未持有的补足 20 只。下一交易日开盘执行。
回测（2017–2026，含分红、扣成本）：年化约 9.3%，最大回撤约 -23%，见 reports/factor_portfolio.md、reports/robustness.md。

小资金版（anchor.small）：同一个排名，只持有 5 只，跌出前 15 名才换，和大版同一天调仓。
回测（2017–2026，含分红、扣成本）：年化约 11.9%，最大回撤约 -25%，见 reports/anchor_small.md。

状态保存在 data/portfolio/：
  anchor.json / anchor_small.json                  当前持仓、上次调仓日期、本次变动
  anchor_history.csv / anchor_small_history.csv    每次调仓的买入 / 卖出记录
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import store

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
    return today.weekday() == A["rebalance_weekday"] or (today - last).days >= A["max_gap_days"]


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
