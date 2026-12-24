"""每天收盘的"信号 + 相关股票价格"记录，给网页按任意金额重算纸上账户用（site/sim.js）。

文件：data/portfolio/tape/YYYY-MM.json，一个月一个，只追加。
  {"names": {代码: 名称}, "fac": {代码: [[日期, 复权因子], ...]（只在变化时记）}, "days": [
     {"d": 日期, "i": 第几个交易日（只用来算隔了几天）, "idx": 沪深300 收盘, "sig": {"JS": [...], "DL": [...], "AN": [...], "SP": [...], "A": [...], "B": [...], "C": [...]},
      "px": {代码: [开盘, 收盘] 或 [开盘, 收盘, 标记]}}]}
标记：1 = 开盘涨停买不进，2 = 一字跌停卖不出，4 = 当天没有成交。
2026-12-24 起 sig 里多三种，给新做法的纸上账户用：FD = 带防火门的简单做法，ML = 机器选股（名单是 ["清仓"] 时表示防火门关着），ETF = 黄金、标普500、国债（只为了记价格）。
价格记的是信号里出现过的股票，出现后再跟踪 KEEP 个交易日（最长的持有期是 60 天，留了余量）。
"""
from __future__ import annotations

import json
import math

import pandas as pd

from . import store

DIR = store.DATA / "portfolio" / "tape"
KEEP = 90
KEYS = {"JS": "jingshui", "DL": "duli", "A": "A", "B": "B", "C": "C"}


def _num(x, nd):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, nd) if math.isfinite(x) else None


def _codes(sig: dict) -> set:
    return {c for v in sig.values() for c in v if c != "清仓"}


def signals(lists: dict, anchor_lists: dict) -> dict:
    return {**{k: list(lists.get(v) or []) for k, v in KEYS.items()}, "AN": list(anchor_lists.get("anchor") or []), "SP": list(anchor_lists.get("simple") or [])}


def row(q, nd: int = 3) -> list | None:
    """一只股票当天的 [开盘, 收盘, 标记]。q：当天行情（open、price、high、volume、limit_up、limit_down）。"""
    op, cl = _num(q["open"], nd), _num(q["price"], nd)
    if cl is None or cl <= 0:
        return None
    flag, vol = 0, _num(q["volume"], 0)
    if op is None or op <= 0 or not vol or vol <= 0:
        flag |= 4
    else:
        up, dn, hi = _num(q["limit_up"], 6), _num(q["limit_down"], 6), _num(q["high"], 6)
        if up is not None and float(q["open"]) >= up - 0.001:
            flag |= 1
        if dn is not None and hi is not None and float(q["open"]) <= dn + 0.001 and hi <= dn + 0.001:
            flag |= 2
    return [op or 0, cl, flag] if flag else [op, cl]


def entry(day: str, i: int, idx: float, sig: dict, codes, qi: pd.DataFrame, nd: int = 3) -> dict:
    px = {}
    for c in codes:
        r = row(qi.loc[c], nd) if c in qi.index else None
        if r:
            px[c] = r
    return {"d": day, "i": int(i), "idx": _num(idx, 3), "sig": sig, "px": px}


def months() -> list[str]:
    return sorted(p.stem for p in DIR.glob("*.json")) if DIR.exists() else []


def _note(book: dict, day: str, codes, fac, names) -> None:
    """记下这些股票的复权因子（变了才记）和名称。"""
    for c in sorted(codes):
        v = _num(fac.get(c), 8)
        h = book["fac"].setdefault(c, [])
        if v is not None and (not h or h[-1][1] != v):          # 每个月的文件里，每只股票至少有一条
            h.append([day, v])
        if names.get(c):
            book["names"][c] = names.get(c)


def fill(day: str, extra: dict, qi: pd.DataFrame, fac: pd.Series, names) -> list[str]:
    """当天已经记过，后来才算出来的名单（新做法）补进去；已经有的一律不改。返回补了哪几种。"""
    f = DIR / f"{day[:7]}.json"
    if not f.exists():
        return []
    book = json.loads(f.read_text(encoding="utf-8"))
    x = book["days"][-1] if book["days"] else {}
    new = {k: list(v) for k, v in extra.items() if v and k not in x.get("sig", {})}
    if x.get("d") != day or not new:
        return []
    for c in sorted(_codes(new) - set(x["px"])):
        r = row(qi.loc[c]) if c in qi.index else None
        if r:
            x["px"][c] = r
    x["sig"].update(new)
    _note(book, day, _codes(new), fac, names)
    f.write_text(json.dumps(book, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return list(new)


def last_factor(code: str) -> tuple[str | None, float, float | None]:
    """上一次记的 (日期, 复权因子, 收盘价)，给 ETF 算因子用。没记过就是 (None, 1.0, None)。"""
    for m in months()[::-1][:4]:
        book = json.loads((DIR / f"{m}.json").read_text(encoding="utf-8"))
        for x in book["days"][::-1]:
            if code in x["px"]:
                return x["d"], (book["fac"].get(code) or [[None, 1.0]])[-1][1], x["px"][code][1]
    return None, 1.0, None


def append(day: str, lists: dict, anchor_lists: dict, qi: pd.DataFrame, fac: pd.Series, names, trade_days: pd.DatetimeIndex, idx: float, extra: dict | None = None) -> bool:
    """收盘后记一天。同一天只记第一次。extra：新做法的名单。返回是否新记了。"""
    ms = months()
    recent = []
    for m in ms[-6:]:
        recent += json.loads((DIR / f"{m}.json").read_text(encoding="utf-8"))["days"]
    if recent and recent[-1]["d"] >= day:
        return False
    sig = {**signals(lists, anchor_lists), **{k: list(v) for k, v in (extra or {}).items() if v}}
    codes = _codes(sig).union(*(_codes(r["sig"]) for r in recent[-KEEP:]))
    f = DIR / f"{day[:7]}.json"
    book = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"names": {}, "fac": {}, "days": []}
    # 序号接着上一条往后数。不能直接数 trade_days 有多少天：它只含最近 620 天，每天滚动，数出来天天一样
    n = trade_days <= pd.Timestamp(day)
    i = recent[-1]["i"] + int((n & (trade_days > pd.Timestamp(recent[-1]["d"]))).sum()) if recent else int(n.sum())
    book["days"].append(entry(day, i, idx, sig, sorted(codes), qi))
    _note(book, day, codes, fac, names)
    DIR.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(book, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return True
