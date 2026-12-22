"""标准 A / B / C 的第二步：形态选出来以后，看环境、再筛一遍、按优先顺序取前几只。实盘和回测共用。

形态（周线、回踩、放量等）在 strategy.compute 里算，输出 buy_A / buy_B / buy_C；这里按 config 的 strategies.*.env 和 pick 处理：
  env.market_ma    沪深300 收盘在 N 周均线上方才开仓
  env.sector_top   所在一级行业 20 日涨幅排名（0~1）不低于此值
  pick.turnover_max / pb_max   20 日平均换手率、市净率在基础过滤后的股票里排名（0~1，越小越低）不高于此值
  pick.order / top             当天剩下的按 order 从小到大排，只买前 top 只：vol 20 日波动率、turnover 换手率、small_cap 流通市值
规则来源：reports/abc_env.md、reports/abc_mix.md。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import fundpanel, store, strategy
from . import indicators as ind

KEYS = ("A", "B", "C")
WATCH = 30                  # 观察名单最多列几只


def factors(w: dict, qfq: pd.DataFrame, fund: dict, live: bool = False) -> dict:
    """宽表：vol 波动率、turnover 换手率、pb 市净率、small_cap 流通市值。live=True 时最新财报公布即用。"""
    c, v = w["close"], w["volume"]
    dates, codes = c.index, list(c.columns)
    fmv = fund["float_mv"]
    sh = store.read_meta("shares").set_index("code")
    fin = fundpanel._read("fin_q").dropna(subset=["equity"]).sort_values(["code", "period"]).copy()
    fin["avail"] = fin["period"].map(fundpanel.avail_date)
    if live:
        fin["avail"] = fin["avail"].where(fin["avail"] <= dates[-1], dates[-1])
    eq = fundpanel._asof_wide(fin, "equity", dates, codes)
    tmv = fmv * (sh["total_shares"] / sh["float_shares"]).reindex(codes).values
    return {"vol": (c / ind.prev_valid(c) - 1).rolling(20, min_periods=15).std(),
            "turnover": (v * 100 * qfq / fmv).rolling(20, min_periods=10).mean(),
            "pb": tmv / eq.where(eq > 0), "small_cap": fmv}


def select(form: np.ndarray, rule: dict, X: dict) -> tuple[np.ndarray, np.ndarray]:
    """form：形态信号。rule：market_ma、sector_top、turnover_max、pb_max、order、top（缺 = 不要求）。
    X：market {N: 每天是否强势}、sector 行业排名、turnover / pb 百分位、key {名称: 排序值}。
    返回（不看大盘时的候选，当天优先顺序 1 = 最先；没有 order 时为 None）。"""
    S = form.copy()
    if rule.get("sector_top"):
        S &= np.nan_to_num(X["sector"], nan=-1) >= rule["sector_top"]
    if rule.get("turnover_max"):
        S &= np.nan_to_num(X["turnover"], nan=9) <= rule["turnover_max"]
    if rule.get("pb_max"):
        S &= np.nan_to_num(X["pb"], nan=9) <= rule["pb_max"]
    if not rule.get("order"):
        return S, None
    r = pd.DataFrame(np.where(S, X["key"][rule["order"]], np.nan)).rank(axis=1, method="first").values
    return S & np.isfinite(r), r


def buys(form: np.ndarray, rule: dict, X: dict) -> np.ndarray:
    S, r = select(form, rule, X)
    if r is not None and rule.get("top"):
        S = S & (r <= rule["top"])
    if rule.get("market_ma"):
        S = S & X["market"][rule["market_ma"]][:, None]
    return S


def rule_of(cfg: dict, k: str) -> dict:
    s = cfg["strategies"][k]
    return {**(s.get("env") or {}), **(s.get("pick") or {})}


def inputs(res: dict, F: dict, idx_close: pd.Series, mas=(20,)) -> dict:
    U = res["filt"].fillna(False).astype(bool)
    d = U.index
    P = lambda x: x.where(U).rank(axis=1, pct=True).values  # noqa: E731
    mk = {n: strategy.market_state(idx_close, n)["ok"].reindex(d).ffill().fillna(False).values.astype(bool) for n in mas}
    return {"market": mk, "sector": res["ind_rank"].reindex(index=d, columns=U.columns).values.astype(float),
            "turnover": P(F["turnover"]), "pb": P(F["pb"]), "key": {k: F[k].values for k in ("vol", "turnover", "small_cap")}}


def today(res: dict, F: dict, idx_close: pd.Series, cfg: dict, exclude=()) -> dict:
    """最后一个交易日的名单：{k: {"buy": [...], "watch": [...], "market_ok", "n_form", "n_cand", "rows"}}，都按优先顺序排。
    大盘弱势时 buy 为空，本来会买的排在观察名单最前面。"""
    codes = np.array(res["filt"].columns)
    d1 = res["filt"].index[-1:]
    one = {k: (v.loc[d1] if isinstance(v, pd.DataFrame) else v) for k, v in res.items() if k in ("filt", "ind_rank") or k.startswith("buy_")}
    X = inputs(one, {k: v.loc[d1] for k, v in F.items()}, idx_close,
               sorted({rule_of(cfg, k).get("market_ma") or 20 for k in KEYS}))
    bad = np.isin(codes, list(exclude))
    out = {}
    for k in KEYS:
        rule = rule_of(cfg, k)
        form = one[f"buy_{k}"].fillna(False).values.astype(bool) & ~bad[None, :]
        S, r = select(form, rule, X)
        j = np.flatnonzero(S[0])
        j = j[np.argsort(r[0, j], kind="stable")] if r is not None else j
        ok = bool(X["market"][rule["market_ma"]][-1]) if rule.get("market_ma") else True
        n = rule.get("top") or len(j)
        order = list(codes[j])
        buy = order[:n] if ok else []
        watch = order[len(buy):len(buy) + WATCH]
        out[k] = {"buy": buy, "watch": watch, "market_ok": ok, "n_form": int(form.sum()), "n_cand": len(j),
                  "rows": [{"code": c, "rank": i + 1, "vol": float(F["vol"].at[d1[0], c]), "turnover": float(F["turnover"].at[d1[0], c]),
                            "pb": float(F["pb"].at[d1[0], c]), "float_mv": float(F["small_cap"].at[d1[0], c])}
                           for i, c in enumerate(order[:len(buy) + len(watch)])]}
    return out
