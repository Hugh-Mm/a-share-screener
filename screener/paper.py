"""纸上交易：每个选股池一个模拟账户，每天收盘结算，记录每笔盈亏和原因。

规则（所有账户相同）：
  收盘决定 → 第二天开盘成交（实际在第二天收盘那次运行时，用当天开盘价结算）
  开盘涨停买不进、一字跌停卖不出、停牌不交易；买入按 100 股取整
  成本：佣金、印花税、滑点同 config.backtest
  收益按后复权价计算（分红送股不会被当成亏损）
静水回踩 / A / B / C：最多 slots 只，每只 = 总资产 ÷ slots；收盘涨幅 ≥ take_profit 或持有满 max_days 个交易日卖出；不设止损
独立思考（round: true）：恐慌日才买，一轮全部卖完才开下一轮；持有满 max_days 个交易日卖出，不止盈；
  单子里前 slots 只是正选，后面的是替补（正选开盘买不进时按顺序补上）
压舱石：跟随压舱石的持仓名单，调仓时卖出被剔除的、买入新进的，等权
简单做法：每 4 周按排名记一次前 60 名（screener/simple.py）；持有的跌出前"只数 × 3"名就卖，空位按排名从前往后补
组合账户（config 的 paper.combos）：起始资金平分成几份，每份是一个子账户（键名如 MX.JS），各自按对应策略的规则下单，合起来算净值；
  每 rebalance_months 个月拉平一次：只在子账户之间转现金，不为此卖股票，转不够的等有现金了再转（最多等 90 天）
小账户（config 的 paper.small，键名前加 S.，如 S.JS、S.MX.JS）：同样的规则、2 万元起始资金，另外加上小资金的限制：
  佣金每笔最低 5 元；只买主板；一手超过每只的额度就换下一只

盈亏原因：把每笔收益拆成"大盘（沪深300）+ 行业相对大盘 + 个股相对行业"三段，取影响最大的一段；
另外标出持有期间的业绩预告（偏负面）和单日大跌。

状态文件：data/portfolio/paper.json
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from . import simple, store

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


def combos_cfg(cfg: dict) -> dict:
    """全部组合账户（含 2 万元的）：{键: {name, parts, rebalance_months, capital, slots, flags}}。"""
    P = cfg["paper"]
    sm = P.get("small") or {}
    out = {k: {**c, "capital": float(P["capital"]), "slots": {}, "flags": {}} for k, c in (P.get("combos") or {}).items()}
    for k, slots in (sm.get("combos") or {}).items():
        out["S." + k] = {**P["combos"][k], "capital": float(sm["capital"]), "slots": slots, "flags": _small_flags(sm)}
    return out


def _small_flags(sm: dict) -> dict:
    return {"small": True, **{k: sm.get(k) for k in ("min_fee", "main_only", "afford")}}


def books_cfg(cfg: dict) -> dict:
    """全部账户的规则：单策略账户 + 组合的子账户（带 combo 字段）+ 2 万元小账户（带 small 字段）。"""
    P = cfg["paper"]
    out = {k: _slots(b, float(P["capital"]), cfg) for k, b in P["books"].items()}
    sm = P.get("small") or {}
    for k in sm.get("books") or []:
        out["S." + k] = {**_slots(P["books"][k], float(sm["capital"]), cfg), **_small_flags(sm), "capital": float(sm["capital"])}
    for ck, c in combos_cfg(cfg).items():
        for p in c["parts"]:
            b = {**P["books"][p], **c["flags"], "combo": ck, "part": p, "capital": c["capital"] / len(c["parts"])}
            if c["slots"].get(p):
                b["slots"] = c["slots"][p]
            out[f"{ck}.{p}"] = b
    return out


def _slots(b: dict, cap: float, cfg: dict) -> dict:
    """简单做法的只数按金额定。"""
    return {**b, "slots": simple.slots(cap, cfg)} if b["source"] == "simple" else b


def no_right(code: str) -> str | None:
    """小账户没有权限的板块。"""
    if code.startswith(("sz300", "sz301", "sz302")):
        return "创业板"
    return "科创板" if code.startswith(("sh688", "sh689")) else None


def _fit(cands: list, b: dict, book: dict, slots: int, free: int, qi: pd.DataFrame, fac: pd.Series, bc: dict, day: str, names) -> list:
    """小账户：去掉没权限的、一手都买不起的，后面的往前补。排在前面却被去掉的记进"没成交的单子"。"""
    if not cands or not (b.get("main_only") or b.get("afford")):
        return cands
    per = _equity(book, qi, fac) / slots
    then = "先空着" if b["source"].startswith("anchor") else "换下一只"
    seen = {x["code"] for x in book["skipped"][-10:]}          # 同一只不天天重复记
    out = []
    for c in cands:
        px = _f(qi["price"].get(c)) if c in qi.index else float("nan")
        lot = 100 * px * (1 + bc["slippage"] + 0.01) + (b.get("min_fee") or 0)          # 留 1% 给第二天高开
        why = f"没有{no_right(c)}权限，{then}" if b.get("main_only") and no_right(c) else \
            f"一手约 {100 * px:.0f} 元，超过每只的额度 {per:.0f} 元，{then}" if b.get("afford") and _ok(lot) and lot > per else None
        if why is None:
            out.append(c)
        elif len(out) < free and c not in seen:
            book["skipped"].append({"date": day, "code": c, "name": names.get(c, ""), "what": "买入", "why": why})
    return out


def ensure_books(state: dict, cfg: dict, day: str, idx_close: float) -> None:
    P = cfg["paper"]
    for k, b in books_cfg(cfg).items():
        if k not in state["books"]:
            cap = float(b.get("capital") or P["capital"])
            state["books"][k] = {"name": b["name"], "start": day, "idx_start": idx_close, "cash": cap,
                                 "capital": cap, "positions": [], "pending_buys": [],
                                 "pending_sells": [], "closed": [], "skipped": [], "nav": [[day, 1.0, 0.0]]}
        state["books"][k]["name"] = b["name"]
    for ck, c in combos_cfg(cfg).items():
        x = state.setdefault("combos", {}).setdefault(ck, {"start": day, "idx_start": idx_close, "capital": c["capital"],
                                                            "rebalanced": day, "transfers": [], "nav": [[day, 1.0, 0.0]]})
        x["name"] = c["name"]


def _settle_combos(state: dict, day: str, qi: pd.DataFrame, fac: pd.Series, cfg: dict) -> None:
    """记组合净值；到期时在子账户之间转现金拉平。"""
    rules = combos_cfg(cfg)
    for ck, x in (state.get("combos") or {}).items():
        if ck not in rules:
            continue
        books = {p: state["books"][f"{ck}.{p}"] for p in rules[ck]["parts"]}
        eq = {p: _equity(b, qi, fac) for p, b in books.items()}
        total = sum(eq.values())
        row = [day, total / x["capital"], 1 - sum(b["cash"] for b in books.values()) / total if total > 0 else 0.0]
        if x["nav"] and x["nav"][-1][0] == day:
            x["nav"][-1] = row
        else:
            x["nav"].append(row)
        due = pd.Timestamp(x["rebalanced"]) + pd.DateOffset(months=rules[ck].get("rebalance_months") or 12)
        if pd.Timestamp(day) < due:
            continue
        gap = {p: e - total / len(eq) for p, e in eq.items()}
        if max(abs(g) for g in gap.values()) > 0.02 * total:
            give = {p: min(g, books[p]["cash"]) for p, g in gap.items() if g > 0}
            need = {p: -g for p, g in gap.items() if g < 0}
            amt = min(sum(give.values()), sum(need.values()))
            if amt > 0.001 * total:
                move = {**{p: -amt * g / sum(give.values()) for p, g in give.items()}, **{p: amt * g / sum(need.values()) for p, g in need.items()}}
                for p, m in move.items():               # 转账不算盈亏：资金和起始资金同比例变，子账户净值不变
                    books[p]["cash"] += m
                    books[p]["capital"] *= (eq[p] + m) / eq[p]
                    gap[p] += m
                x["transfers"].append({"date": day, **{p: round(m, 2) for p, m in move.items()}})
        if max(abs(g) for g in gap.values()) <= 0.02 * total or pd.Timestamp(day) >= due + pd.Timedelta(days=90):
            x["rebalanced"] = day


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
    rules = books_cfg(cfg)
    for key, book in state["books"].items():
        bcfg = rules.get(key, {})
        mf = bcfg.get("min_fee") or 0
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
            proceeds = gross * (1 - comm - stamp) if gross * comm >= mf else gross * (1 - stamp) - mf
            book["cash"] += proceeds
            book["fees"] = book.get("fees", 0.0) + gross - proceeds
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
                if mf:
                    per = min(equity / slots, book["cash"]) - max(mf, per * comm)
                sh = int(per / px // 100 * 100)
                if sh <= 0:
                    why = "资金不足 100 股，放弃"
            if why:
                book["skipped"].append({"date": day, "code": c, "name": o.get("name", ""), "what": "买入", "why": why})
                continue
            cost = sh * px * (1 + comm) if sh * px * comm >= mf else sh * px + mf
            book["cash"] -= cost
            book["fees"] = book.get("fees", 0.0) + cost - sh * px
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
    _settle_combos(state, day, qi, fac, cfg)
    state["settled"] = day


# ------------------------------------------------------------------ 收盘决定明天的买卖

def remember(state: dict, day: str, lists: dict, anchor_lists: dict) -> None:
    """记下这一天收盘定下的信号，给网页"持仓"页用（盘中更新时不会变）。同一天只记第一次。"""
    if (state.get("last") or {}).get("day") != day:
        state["last"] = {"day": day, "JS": list(lists.get("jingshui") or []), "DL": list(lists.get("duli") or []),
                         "AN": list(anchor_lists.get("anchor") or [])}


def needed(state: dict, lists: dict, anchor_lists: dict) -> set:
    """今天结算和下单必须有行情的股票：持仓、昨天定下的单子、今天的名单。缺一只，买单就会被当成停牌放弃。"""
    out = {c for v in [*lists.values(), *anchor_lists.values()] for c in v}
    for b in state["books"].values():
        out |= {x["code"] for k in ("positions", "pending_buys", "pending_sells") for x in b[k]}
    return out


def plan_cfg(cfg: dict) -> dict:
    """网页"持仓"页要用的参数：本金分配在 paper.plan，卖法和成本直接取现行规则，避免两边不一致。"""
    P = cfg["paper"]
    bc = cfg["backtest"]
    rules = {k: {"name": b["name"], "slots": b.get("slots") or cfg["anchor"]["hold"], "take_profit": b.get("take_profit"), "max_days": b.get("max_days"), "round": bool(b.get("round"))}
             for k, b in P["books"].items()}
    rules["SP"] |= {"slots": simple.slots(float(P["capital"]), cfg), "by_cap": cfg["simple"]["by_cap"], "keep_mult": cfg["simple"]["keep_mult"]}
    if P["plan"].get("extra"):                                  # 新做法的几份资金（只在网页上按每日记录算，这里不记账）
        E = P["plan"]["extra"]
        rules |= {"FD": {"name": "简单做法（防火门）", "keep_mult": cfg["simple"]["keep_mult"]}, "ML": {"name": cfg["machine"]["name"], "slots": cfg["machine"]["slots"], "keep_mult": cfg["machine"]["keep_mult"]},
                  "ETF": {"name": "黄金、标普500、国债", "fixed": list(E["etf"]), "any_lot": E["any_lot"]}, "BD": {"name": "国债", "fixed": list(E["any_lot"]), "any_lot": E["any_lot"]}}
    return {**P["plan"], "rules": rules, "keep_rank": cfg["anchor"]["keep_rank"], "rebalance_months": P["combos"]["MX"].get("rebalance_months") or 12, "take_profit": P["books"]["JS"]["take_profit"], "js_days": P["books"]["JS"]["max_days"], "dl_days": P["books"]["DL"]["max_days"],
            "commission": bc["commission"], "stamp_tax": bc["stamp_tax"], "slippage": bc["slippage"]}


def decide(state: dict, day: str, lists: dict, anchor_lists: dict, qi: pd.DataFrame, fac: pd.Series,
           cfg: dict, ctx: dict, only: list | None = None) -> None:
    """lists：source -> 当天信号代码（已按优先顺序排好）；
    anchor_lists：{"anchor": 压舱石当前持仓, "anchor_small": 小资金版当前持仓}。
    only：只处理这几个账户（新加的账户补初始化用），此时不检查当天是否已经决定过。"""
    if only is None and state.get("decided") == day:
        return
    names, ind_map = ctx["names"], ctx["ind_map"]
    trade_days = ctx["trade_days"]
    rules = books_cfg(cfg)
    for key, book in state["books"].items():
        b = rules.get(key)
        if not b or (only is not None and key not in only):
            continue
        held = {p["code"]: p for p in book["positions"]}
        selling = {o["code"] for o in book["pending_sells"]}
        if b["source"] == "simple":
            slots = b["slots"]
            zone = list(anchor_lists.get("simple") or [])[: slots * cfg["simple"]["keep_mult"]]      # 名单取不到时为空：不买也不卖
            for c in held:
                if zone and c not in zone and c not in selling:
                    book["pending_sells"].append({"code": c, "decided": day, "reason": f"调仓：排名跌出前 {slots * cfg['simple']['keep_mult']} 名", "kind": "调仓"})
            cands = [c for c in zone if c not in held]
            note = f"{b['name']}，排名靠前"
        elif b["source"].startswith("anchor"):
            target = list(dict.fromkeys(anchor_lists.get(b["source"], [])))
            tset = set(target)
            keep_rank = b.get("keep_rank") or cfg["anchor"]["keep_rank"]
            for c, p in held.items():
                if tset and c not in tset and c not in selling:          # 名单是空的 = 没取到，不能当成"全部剔除"去清仓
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
        if b.get("round") and any(c not in selling for c in held):      # 这一轮还没卖完，不加仓
            cands = []
        cands = _fit(cands, b, book, slots, free, qi, fac, cfg["backtest"], day, names)
        backup = max(len(cands) - free, 0) if b.get("round") else 0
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

def _idx_line(idx, nav, start):
    return [[d, float(idx.get(pd.Timestamp(d), np.nan)) / start] for d, *_ in nav if pd.Timestamp(d) in idx.index] if start else []


def _closed_stats(closed: list) -> dict:
    rets = np.array([x["ret"] for x in closed]) if closed else np.array([])
    wins, losses = rets[rets > 0], rets[rets <= 0]
    causes, exits = {}, {}
    for x in closed:
        if x["ret"] <= 0:
            causes[x["cause"]] = causes.get(x["cause"], 0) + 1
        exits[x["exit"] or "-"] = exits.get(x["exit"] or "-", 0) + 1
    return {"realized": round(float(sum(x["pnl"] for x in closed)), 2), "n_closed": len(closed), "n_win": int(len(wins)), "n_loss": int(len(losses)),
            "win_rate": float(len(wins) / len(rets)) if len(rets) else None,
            "avg_win": float(wins.mean()) if len(wins) else None, "avg_loss": float(losses.mean()) if len(losses) else None,
            "best": max(closed, key=lambda x: x["ret"]) if closed else None, "worst": min(closed, key=lambda x: x["ret"]) if closed else None,
            "loss_causes": causes, "exits": exits, "closed": list(reversed(closed[-300:]))}


def _combo_out(ck: str, x: dict, subs: list, idx: pd.Series, today: str) -> dict:
    """组合账户：把子账户合起来，格式和单策略账户一样，另加 parts（每份的情况）。每行带 from = 来自哪个策略。"""
    eq = sum(e for *_, e in subs)
    subs = [(o, b) for o, b, _ in subs]
    tag = lambda rows, o: [{**r, "from": o["name"]} for r in rows]  # noqa: E731
    join = lambda k: [r for o, _ in subs for r in tag(o[k], o)]  # noqa: E731
    closed = sorted((r for o, b in subs for r in tag(b["closed"], o)), key=lambda r: r["sell_date"])
    pos = join("positions")
    for p in pos:
        p["weight"] = p["value"] / eq if eq > 0 else None
    nav = x["nav"]
    v = np.array([r[1] for r in nav] + [eq / x["capital"]])
    return {"key": ck, "name": x["name"], "source": "combo", "slots": sum(o["slots"] for o, _ in subs), "start": x["start"], "capital": x["capital"],
            "equity": round(eq, 2), "cash": round(sum(o["cash"] for o, _ in subs), 2), "ret": eq / x["capital"] - 1,
            "idx_ret": float(idx.iloc[-1]) / x["idx_start"] - 1 if len(idx) and x.get("idx_start") else None,
            "group": subs[0][0]["group"], "fees": round(sum(o["fees"] for o, _ in subs), 2),
            "mdd": float((v / np.maximum.accumulate(v) - 1).min()), "unrealized": round(sum(o["unrealized"] for o, _ in subs), 2),
            **_closed_stats(closed), "positions": pos, "pending_buys": join("pending_buys"), "pending_sells": join("pending_sells"),
            "skipped": sorted(join("skipped"), key=lambda r: r["date"], reverse=True)[:50],
            "nav": nav + ([[today, eq / x["capital"], None]] if nav and nav[-1][0] != today else []), "idx": _idx_line(idx, nav, x.get("idx_start")),
            "rebalanced": x["rebalanced"], "transfers": x["transfers"],
            "parts": [{"name": o["name"], "equity": o["equity"], "weight": o["equity"] / eq if eq > 0 else None, "ret": o["ret"], "cash": o["cash"],
                       "n": len(o["positions"]), "slots": o["slots"], "n_closed": o["n_closed"], "win_rate": o["win_rate"]} for o, _ in subs]}


def summary(state: dict, qi: pd.DataFrame, fac: pd.Series, cfg: dict, ctx: dict, today: str) -> dict:
    books, parts = [], {}
    idx = ctx["idx"]
    rules = books_cfg(cfg)
    for key, book in state["books"].items():
        b = rules.get(key, {})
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
        out = {
            "key": key, "name": book["name"], "source": b.get("source"), "slots": b.get("slots") or cfg["anchor"]["hold"],
            "take_profit": b.get("take_profit"), "max_days": b.get("max_days"),
            "start": book["start"], "capital": cap, "equity": round(eq_now, 2), "cash": round(book["cash"], 2),
            "ret": eq_now / cap - 1, "idx_ret": idx_now / book["idx_start"] - 1 if book.get("idx_start") else None,
            "group": "small" if b.get("small") else "big", "fees": round(book.get("fees", 0.0), 2),
            "mdd": mdd, "unrealized": round(unreal, 2), **_closed_stats(book["closed"]), "positions": pos_rows,
            "pending_buys": book["pending_buys"], "pending_sells": book["pending_sells"],
            "skipped": list(reversed(book["skipped"][-50:])),
            "nav": nav + ([[today, eq_now / cap, None]] if nav and nav[-1][0] != today else []),
            "idx": _idx_line(idx, nav, book.get("idx_start")),
        }
        if b.get("combo"):
            parts.setdefault(b["combo"], []).append((out, book, eq_now))
        else:
            books.append(out)
    for ck, x in (state.get("combos") or {}).items():
        if ck in parts:
            books.insert(0, _combo_out(ck, x, parts[ck], idx, today))
    sm = cfg["paper"].get("small") or {}
    return clean({"books": books, "last": state.get("last"), "plan": plan_cfg(cfg), "settled": state.get("settled"), "decided": state.get("decided"),
                  "capital": cfg["paper"]["capital"], "small": {k: sm.get(k) for k in ("capital", "min_fee")}})
