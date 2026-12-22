"""纸上交易：每个选股池一个模拟账户，每天收盘结算，记录每笔盈亏和原因。

规则（所有账户相同）：
  收盘决定 → 第二天开盘成交（实际在第二天收盘那次运行时，用当天开盘价结算）
  开盘涨停买不进、一字跌停卖不出、停牌不交易；买入按 100 股取整
  成本：佣金、印花税、滑点同 config.backtest
  收益按后复权价计算（分红送股不会被当成亏损）
净水回踩 / A / B / C：最多 slots 只，每只 = 总资产 ÷ slots；收盘涨幅 ≥ take_profit 或持有满 max_days 个交易日卖出；不设止损
独立思考（round: true）：恐慌日才买，一轮全部卖完才开下一轮；持有满 max_days 个交易日卖出，不止盈；
  单子里前 slots 只是正选，后面的是替补（正选开盘买不进时按顺序补上）
压舱石：跟随压舱石的持仓名单，调仓时卖出被剔除的、买入新进的，每只 = 总资产 ÷ 20

盈亏原因：把每笔收益拆成"大盘（沪深300）+ 行业相对大盘 + 个股相对行业"三段，取影响最大的一段；
另外标出持有期间的业绩预告（偏负面）和单日大跌。

状态文件：data/portfolio/paper.json
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from . import store

STATE = store.DATA / "portfolio" / "paper.json"


# ------------------------------------------------------------------ 状态

def load() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"books": {}, "settled": None, "decided": None}


def save(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(clean(state), ensure_ascii=False, indent=1, default=_json), encoding="utf-8")


def clean(x):
    """把 NaN / inf 换成 None、numpy 数字换成 Python 数字（网页的 JSON 不认 NaN）。"""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _json(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, (pd.Timestamp,)):
        return x.strftime("%Y-%m-%d")
    return str(x)


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return x


def _ok(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def ensure_books(state: dict, cfg: dict, day: str, idx_close: float) -> None:
    P = cfg["paper"]
    for k, b in P["books"].items():
        if k not in state["books"]:
            state["books"][k] = {"name": b["name"], "start": day, "idx_start": idx_close, "cash": float(P["capital"]),
                                 "capital": float(P["capital"]), "positions": [], "pending_buys": [],
                                 "pending_sells": [], "closed": [], "skipped": [], "nav": [[day, 1.0, 0.0]]}
        state["books"][k]["name"] = b["name"]


# ------------------------------------------------------------------ 估值

def _pos_value(p: dict, price: float, fac: float) -> float:
    """持仓市值（按后复权折算，分红送股不影响）。price 取不到时用上次价格。"""
    if not _ok(price) or price <= 0 or not _ok(fac):
        price, fac = p["last_px"], p["last_fac"]
    return p["shares"] * price * fac / p["buy_fac"]


def _equity(book: dict, qi: pd.DataFrame, fac: pd.Series, field: str = "price") -> float:
    v = book["cash"]
    for p in book["positions"]:
        px = _f(qi[field].get(p["code"])) if p["code"] in qi.index else float("nan")
        v += _pos_value(p, px, _f(fac.get(p["code"])))
    return v


# ------------------------------------------------------------------ 结算：今天开盘成交 + 收盘估值

def settle(state: dict, day: str, qi: pd.DataFrame, fac: pd.Series, cfg: dict, ctx: dict) -> None:
    """用今天的开盘价执行昨天收盘定下的买卖，再按今天收盘价估值。同一天只结算一次。"""
    if state.get("settled") == day:
        return
    bc = cfg["backtest"]
    slip, comm, stamp = bc["slippage"], bc["commission"], bc["stamp_tax"]
    for key, book in state["books"].items():
        bcfg = cfg["paper"]["books"].get(key, {})
        slots = bcfg.get("slots") or cfg["anchor"]["hold"]
        prev_eq = book["nav"][-1][1] * book["capital"] if book["nav"] else book["cash"]
        # 1) 卖出
        keep = []
        for o in book["pending_sells"]:
            c = o["code"]
            pos = next((p for p in book["positions"] if p["code"] == c), None)
            if pos is None:
                continue
            q = qi.loc[c] if c in qi.index else None
            op = _f(q["open"]) if q is not None else float("nan")
            if not _ok(op) or op <= 0 or _f(q["volume"]) <= 0:
                o["wait"] = o.get("wait", 0) + 1
                keep.append(o)
                book["skipped"].append({"date": day, "code": c, "name": pos["name"], "what": "卖出", "why": "停牌，顺延"})
                continue
            ld = _f(q.get("limit_down"))
            if _ok(ld) and op <= ld + 0.001 and _f(q["high"]) <= ld + 0.001:
                o["wait"] = o.get("wait", 0) + 1
                keep.append(o)
                book["skipped"].append({"date": day, "code": c, "name": pos["name"], "what": "卖出", "why": "一字跌停卖不出，顺延"})
                continue
            f_now = _f(fac.get(c))
            if not _ok(f_now):
                f_now = pos["last_fac"]
            gross = pos["shares"] * op * (1 - slip) * f_now / pos["buy_fac"]
            proceeds = gross * (1 - comm - stamp)
            book["cash"] += proceeds
            book["positions"] = [p for p in book["positions"] if p["code"] != c]
            book["closed"].append(_close_trade(pos, day, op, proceeds, o, ctx))
        book["pending_sells"] = keep
        # 2) 买入
        equity = prev_eq
        for o in book["pending_buys"]:
            c = o["code"]
            if len(book["positions"]) >= slots or any(p["code"] == c for p in book["positions"]):
                continue
            q = qi.loc[c] if c in qi.index else None
            op = _f(q["open"]) if q is not None else float("nan")
            why = None
            if not _ok(op) or op <= 0 or _f(q["volume"]) <= 0:
                why = "停牌，放弃"
            else:
                lu = _f(q.get("limit_up"))
                if _ok(lu) and op >= lu - 0.001:
                    why = "开盘涨停买不进，放弃"
            if why is None:
                px = op * (1 + slip)
                per = min(equity / slots, book["cash"] / (1 + comm))
                sh = int(per / px // 100 * 100)
                if sh <= 0:
                    why = "资金不足 100 股，放弃"
            if why:
                book["skipped"].append({"date": day, "code": c, "name": o.get("name", ""), "what": "买入", "why": why})
                continue
            cost = sh * px * (1 + comm)
            book["cash"] -= cost
            f_now = _f(fac.get(c))
            book["positions"].append({
                "code": c, "name": o.get("name", ""), "industry": o.get("industry", ""), "signal_date": o["signal_date"],
                "buy_date": day, "buy_open": op, "buy_px": px, "shares": sh, "cost": cost,
                "buy_fac": f_now if _ok(f_now) else 1.0, "last_px": op, "last_fac": f_now if _ok(f_now) else 1.0,
                "note": o.get("note", "")})
        book["pending_buys"] = []
        # 3) 收盘估值
        for p in book["positions"]:
            px = _f(qi["price"].get(p["code"])) if p["code"] in qi.index else float("nan")
            fv = _f(fac.get(p["code"]))
            if _ok(px) and px > 0 and _ok(fv):
                p["last_px"], p["last_fac"] = px, fv
        eq = _equity(book, qi, fac)
        invested = 1 - book["cash"] / eq if eq > 0 else 0.0
        if book["nav"] and book["nav"][-1][0] == day:
            book["nav"][-1] = [day, eq / book["capital"], invested]
        else:
            book["nav"].append([day, eq / book["capital"], invested])
        book["skipped"] = book["skipped"][-200:]
    state["settled"] = day


# ------------------------------------------------------------------ 收盘决定明天的买卖

def decide(state: dict, day: str, lists: dict, anchor_lists: dict, qi: pd.DataFrame, fac: pd.Series,
           cfg: dict, ctx: dict, only: list | None = None) -> None:
    """lists：source -> 当天信号代码（已按优先顺序排好）；
    anchor_lists：{"anchor": 压舱石当前持仓, "anchor_small": 小资金版当前持仓}。
    only：只处理这几个账户（新加的账户补初始化用），此时不检查当天是否已经决定过。"""
    if only is None and state.get("decided") == day:
        return
    names, ind_map = ctx["names"], ctx["ind_map"]
    trade_days = ctx["trade_days"]
    for key, book in state["books"].items():
        b = cfg["paper"]["books"].get(key)
        if not b or (only is not None and key not in only):
            continue
        held = {p["code"]: p for p in book["positions"]}
        selling = {o["code"] for o in book["pending_sells"]}
        if b["source"].startswith("anchor"):
            target = list(dict.fromkeys(anchor_lists.get(b["source"], [])))
            tset = set(target)
            keep_rank = b.get("keep_rank") or cfg["anchor"]["keep_rank"]
            for c, p in held.items():
                if c not in tset and c not in selling:
                    book["pending_sells"].append({"code": c, "decided": day, "reason": "调仓：换手率排名跌出前 "
                                                  f"{keep_rank} 名", "kind": "调仓"})
            slots = b.get("slots") or cfg["anchor"]["hold"]
            cands = [c for c in target if c not in held]
            note = f"{b['name']}调仓买入"
        else:
            tp, md = b.get("take_profit"), b["max_days"]
            for c, p in held.items():
                if c in selling:
                    continue
                px = _f(qi["price"].get(c)) if c in qi.index else float("nan")
                fv = _f(fac.get(c))
                if not (_ok(px) and px > 0 and _ok(fv)):
                    px, fv = p["last_px"], p["last_fac"]
                r = px * fv / (p["buy_open"] * p["buy_fac"]) - 1
                days = _held_days(p["buy_date"], day, trade_days)
                if tp is not None and r >= tp:
                    book["pending_sells"].append({"code": c, "decided": day, "kind": "止盈",
                                                  "reason": f"止盈：收盘涨幅 {r * 100:+.1f}% ≥ +{tp * 100:.0f}%"})
                elif days >= md:
                    book["pending_sells"].append({"code": c, "decided": day, "kind": "到期",
                                                  "reason": f"到期：已持有 {days} 个交易日（上限 {md} 天），收盘涨幅 {r * 100:+.1f}%"})
            slots = b["slots"]
            cands = [c for c in lists.get(b["source"], []) if c not in held]
            note = f"{b['name']}信号"
        selling = {o["code"] for o in book["pending_sells"]}
        free = slots - (len(held) - len([c for c in held if c in selling]))
        backup = 0
        if b.get("round"):
            if any(c not in selling for c in held):      # 这一轮还没卖完，不加仓
                cands = []
            backup = max(len(cands) - free, 0)
        book["pending_buys"] = []
        for c in cands:
            if free + backup <= 0:
                break
            if c in selling:
                continue
            spare = free <= 0
            book["pending_buys"].append({"code": c, "name": names.get(c, ""), "industry": ind_map.get(c, ""),
                                         "signal_date": day, "signal_px": _f(qi["price"].get(c)) if c in qi.index else None,
                                         "note": note + ("（替补：前面的买不进才买）" if spare else ""),
                                         "backup": spare})
            if spare:
                backup -= 1
            else:
                free -= 1
    if only is None:
        state["decided"] = day


def _held_days(buy_date: str, day: str, trade_days: pd.DatetimeIndex) -> int:
    """从买入日到今天（含两端）的交易日数。"""
    a, b = pd.Timestamp(buy_date), pd.Timestamp(day)
    td = trade_days[(trade_days >= a) & (trade_days <= b)]
    return max(len(td), 1)


# ------------------------------------------------------------------ 盈亏原因

def _attrib(code: str, industry: str, d0: str, d1: str, ret: float, ctx: dict) -> dict:
    """d0 买入日、d1 卖出日（或今天）。大盘、行业用 买入前一天收盘 → 卖出前一天收盘（持仓中用今天收盘）。"""
    close, idx, ind_map, fc = ctx["close"], ctx["idx"], ctx["ind_map"], ctx.get("forecast")
    dates = close.index
    t0 = dates[dates < pd.Timestamp(d0)]
    t1 = dates[dates < pd.Timestamp(d1)] if ctx.get("sold") else dates[dates <= pd.Timestamp(d1)]
    out = {"mkt": None, "ind": None, "big_drop": None, "big_drop_date": None, "forecast": None}
    if len(t0) == 0 or len(t1) == 0 or t1[-1] <= t0[-1]:
        return out
    a, b = t0[-1], t1[-1]
    if a in idx.index and b in idx.index:
        out["mkt"] = float(idx.loc[b] / idx.loc[a] - 1)
    if industry:
        peers = [c for c in ind_map.index[ind_map.values == industry] if c in close.columns]
        if peers:
            r = close.loc[b, peers] / close.loc[a, peers] - 1
            r = r[np.isfinite(r)]
            if len(r):
                out["ind"] = float(r.mean())
    if code in close.columns:
        s = close[code].loc[(dates > a) & (dates <= b)].dropna()
        prev = close[code].loc[:a].dropna()
        if len(s) and len(prev):
            dr = pd.concat([prev.tail(1), s]).pct_change().dropna()
            if len(dr) and dr.min() <= -0.05:
                out["big_drop"] = float(dr.min())
                out["big_drop_date"] = dr.idxmin().strftime("%Y-%m-%d")
    if fc is not None and not fc.empty:
        x = fc[(fc["code"] == code) & (fc["ann_date"] >= a) & (fc["ann_date"] <= pd.Timestamp(d1))]
        for r in x.itertuples(index=False):
            t = str(r.text)
            neg = (_ok(_f(r.np_high)) and r.np_high < 0) or any(k in t[:60] for k in ("下降", "减少", "下滑", "亏损"))
            if neg:
                out["forecast"] = f"{r.ann_date:%m-%d} 业绩预告：{t[:40]}"
    return out


def explain(ret: float, att: dict, industry: str) -> tuple[str, str]:
    """返回 (主要原因分类, 说明文字)。"""
    m, i = att.get("mkt"), att.get("ind")
    parts = []
    if m is not None:
        parts.append(f"同期沪深300 {m * 100:+.1f}%")
    if i is not None:
        parts.append(f"行业（{industry}）{i * 100:+.1f}%")
    seg = {}
    if m is not None:
        seg["大盘"] = m
        if i is not None:
            seg["行业"] = i - m
            seg["个股"] = ret - i
        else:
            seg["个股"] = ret - m
    cat = "-"
    if seg:
        if ret < 0:
            k = min(seg, key=seg.get)
            cat = {"大盘": "大盘下跌", "行业": "行业跑输大盘", "个股": "个股跑输行业"}[k] if seg[k] < 0 else "成本与小波动"
        else:
            k = max(seg, key=seg.get)
            cat = {"大盘": "大盘上涨", "行业": "行业跑赢大盘", "个股": "个股跑赢行业"}[k] if seg[k] > 0 else "小幅盈利"
    extra = []
    if att.get("forecast"):
        extra.append(att["forecast"])
        if ret < 0:
            cat = "业绩预告偏负面"
    if att.get("big_drop") is not None:
        extra.append(f"{att['big_drop_date'][5:]} 单日下跌 {att['big_drop'] * 100:.1f}%")
    text = "；".join(parts) + (f"。主要{'拖累' if ret < 0 else '贡献'}：{cat}" if cat != "-" else "")
    if extra:
        text += "。" + "；".join(extra)
    return cat, text


def _close_trade(pos: dict, day: str, sell_open: float, proceeds: float, order: dict, ctx: dict) -> dict:
    ret = proceeds / pos["cost"] - 1
    att = _attrib(pos["code"], pos.get("industry", ""), pos["buy_date"], day, ret, {**ctx, "sold": True})
    cat, text = explain(ret, att, pos.get("industry", ""))
    return {"code": pos["code"], "name": pos["name"], "industry": pos.get("industry", ""),
            "signal_date": pos["signal_date"], "buy_date": pos["buy_date"], "buy_px": round(pos["buy_px"], 3),
            "sell_date": day, "sell_px": round(sell_open, 3), "shares": pos["shares"],
            "days": _held_days(pos["buy_date"], day, ctx["trade_days"]), "pnl": round(proceeds - pos["cost"], 2),
            "ret": round(ret, 5), "exit": order.get("kind", ""), "exit_reason": order.get("reason", ""),
            "cause": cat, "why": text, "mkt": att.get("mkt"), "ind": att.get("ind")}


# ------------------------------------------------------------------ 网页用的汇总

def summary(state: dict, qi: pd.DataFrame, fac: pd.Series, cfg: dict, ctx: dict, today: str) -> dict:
    books = []
    idx = ctx["idx"]
    for key, book in state["books"].items():
        b = cfg["paper"]["books"].get(key, {})
        nav = book["nav"]
        eq_now = _equity(book, qi, fac)
        cap = book["capital"]
        navs = np.array([x[1] for x in nav] + [eq_now / cap])
        mdd = float((navs / np.maximum.accumulate(navs) - 1).min()) if len(navs) else 0.0
        idx_now = float(idx.iloc[-1]) if len(idx) else float("nan")
        pos_rows, unreal = [], 0.0
        for p in book["positions"]:
            c = p["code"]
            px = _f(qi["price"].get(c)) if c in qi.index else float("nan")
            fv = _f(fac.get(c))
            val = _pos_value(p, px, fv)
            pnl = val - p["cost"]
            unreal += pnl
            r = val / p["cost"] - 1
            att = _attrib(c, p.get("industry", ""), p["buy_date"], today, r, {**ctx, "sold": False})
            cat, text = explain(r, att, p.get("industry", ""))
            chg = _f(qi["price"].get(c)) / _f(qi["prev_close"].get(c)) - 1 if c in qi.index else float("nan")
            days = _held_days(p["buy_date"], today, ctx["trade_days"])
            pos_rows.append({"code": c, "name": p["name"], "industry": p.get("industry", ""), "buy_date": p["buy_date"],
                             "buy_px": round(p["buy_px"], 3), "price": px if _ok(px) else None,
                             "chg": chg if _ok(chg) else None, "shares": p["shares"], "value": round(val, 0),
                             "weight": val / eq_now if eq_now > 0 else None, "pnl": round(pnl, 0), "ret": r,
                             "days": days, "cause": cat, "why": text,
                             "selling": any(o["code"] == c for o in book["pending_sells"])})
        closed = book["closed"]
        rets = np.array([x["ret"] for x in closed]) if closed else np.array([])
        wins, losses = rets[rets > 0], rets[rets <= 0]
        real = float(sum(x["pnl"] for x in closed))
        causes = {}
        for x in closed:
            if x["ret"] <= 0:
                causes[x["cause"]] = causes.get(x["cause"], 0) + 1
        exits = {}
        for x in closed:
            exits[x["exit"] or "-"] = exits.get(x["exit"] or "-", 0) + 1
        books.append({
            "key": key, "name": book["name"], "source": b.get("source"), "slots": b.get("slots") or cfg["anchor"]["hold"],
            "take_profit": b.get("take_profit"), "max_days": b.get("max_days"),
            "start": book["start"], "capital": cap, "equity": round(eq_now, 2), "cash": round(book["cash"], 2),
            "ret": eq_now / cap - 1, "idx_ret": idx_now / book["idx_start"] - 1 if book.get("idx_start") else None,
            "mdd": mdd, "realized": round(real, 2), "unrealized": round(unreal, 2), "n_closed": len(closed),
            "n_win": int(len(wins)), "n_loss": int(len(losses)),
            "win_rate": float(len(wins) / len(rets)) if len(rets) else None,
            "avg_win": float(wins.mean()) if len(wins) else None, "avg_loss": float(losses.mean()) if len(losses) else None,
            "best": max(closed, key=lambda x: x["ret"]) if closed else None,
            "worst": min(closed, key=lambda x: x["ret"]) if closed else None,
            "loss_causes": causes, "exits": exits, "positions": pos_rows,
            "closed": list(reversed(closed[-300:])),
            "pending_buys": book["pending_buys"], "pending_sells": book["pending_sells"],
            "skipped": list(reversed(book["skipped"][-50:])),
            "nav": nav + ([[today, eq_now / cap, None]] if nav and nav[-1][0] != today else []),
            "idx": [[d, float(idx.get(pd.Timestamp(d), np.nan)) / book["idx_start"]]
                    for d, *_ in nav if pd.Timestamp(d) in idx.index] if book.get("idx_start") else [],
        })
    return clean({"books": books, "settled": state.get("settled"), "decided": state.get("decided"),
                  "capital": cfg["paper"]["capital"]})
