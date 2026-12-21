"""真实账户逐日模拟：首仓浮动、两阶段卖出、分批止盈、回撤加仓、单只仓位上限。

规则（config.yaml → strategies.A2.position，2026-12 与用户逐条确认）：
  所有判断用收盘价，第二天开盘成交；T+1；100 股整数；涨停买不进、一字跌停卖不出。
  首仓   = 1% ÷ (3×ATR/股价)，限制在 10%~20%；大盘弱势统一 10%；单只 ≤ 总资产 30%；加仓优先于新开仓。
  阶段1（收盘涨幅还没到过 20%）：收盘跌破 3×ATR 移动止损 / 跌破 20 日线 / 10 天涨幅不足 1×ATR /
         周RSI ≥ 70 → 全部卖出。
  阶段2（收盘涨幅 ≥ 20% 后，阶段1规则停用），按顺序：
    还没超过 30% 时：
      1 进入后 2 个交易日内收盘涨幅 < 15%      → 全部卖出
      2 涨幅比最高回落 ≥ 5 个百分点            → 全部卖出
      3 收盘涨幅 > 30%                         → 减仓现有 25%（进入"超过 30%"状态）
      4 进入后满 5 个交易日仍没超过 30%        → 全部卖出
      5 收盘涨幅在 25%~30%（只做一次）         → 减仓现有 50%
    超过 30% 以后：
      涨幅比最高回落 ≥ 5 个百分点（只做一次） → 减仓原持仓 25%
      回撤位（第一次减仓时固定：底 = 摊薄成本，顶 = 最高收盘；收盘超过原最高 3% 才重算）：
        33%：触及后 2 天收盘不破 → 买回最近一次减掉的股数；跌破 → 减仓现有 25%
        50%：触及后 2 天收盘不破 → 加仓现有 50%；跌破 → 减仓现有 25%，进入 50%~66% 区
        50%~66% 区 2 天收盘不破 66% → 加仓现有 50%；跌破 66% → 清仓
  起涨价（买入前 5 日最低价，离买入价 1~3×ATR）：收盘跌到 → 清仓。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Pos:
    j: int
    shares: int = 0
    orig_shares: int = 0
    first_px: float = 0.0
    entry_i: int = 0
    atr0: float = 0.0
    cash_out: float = 0.0          # 累计买入花费（含费用）
    cash_in: float = 0.0           # 累计卖出收回（扣费用）
    stop: float = -np.inf
    max_close: float = 0.0
    held: int = 0
    stage: int = 1
    s2_i: int = -1
    s2_days: int = 0
    max_gain: float = 0.0
    r2530: bool = False
    over30: bool = False
    pb_done: bool = False
    top: float | None = None
    base: float | None = None
    lv: dict = field(default_factory=dict)       # 回撤位状态
    in5066: bool = False
    cnt66: int = 0
    add66: bool = False
    last_reduce: int = 0
    below: int = 0                 # 连续收在止损均线下方的天数
    wrsi_done: bool = False
    start_px: float = 0.0
    events: list = field(default_factory=list)


def _lot(x: float) -> int:
    return int(max(0, x) // 100 * 100)


def simulate(*, dates, codes, O, H, L, C, ATR, MA5, MA20, WRSI, LOW5, BUY, SCORE, MKT, lim, names,
             cfg_pos: dict, exit_cfg: dict, bc: dict, start_i: int, capital: float = 1_000_000.0, seed: int = 0):
    """返回 (equity DataFrame, 成交记录 DataFrame, 每笔持仓汇总 DataFrame)。所有价格为前复权。"""
    P = cfg_pos
    rng = np.random.default_rng(seed)
    slip, comm, stamp = bc["slippage"], bc["commission"], bc["stamp_tax"]
    n, m = C.shape
    cash = capital
    pos: dict[int, Pos] = {}
    orders: list[dict] = []          # 次日开盘执行
    fills, closed, curve = [], [], []
    last_px = np.full(m, np.nan)

    def equity_now():
        return cash + sum(p.shares * last_px[j] for j, p in pos.items() if np.isfinite(last_px[j]))

    def gain(p, c):
        return c / p.first_px - 1

    for i in range(start_i, n):
        # ------------------------------------------------ 1) 开盘执行昨天收盘下的单
        orders.sort(key=lambda o: {"sell": 0, "add": 1, "buy": 2}[o["side"]])
        keep = []
        for o in orders:
            j = o["j"]
            op = O[i, j]
            prev = C[i - 1, j] if i > 0 else np.nan
            if not np.isfinite(op):                         # 停牌：顺延
                keep.append(o)
                continue
            if o["side"] == "sell":
                p = pos.get(j)
                if p is None or p.shares == 0:
                    continue
                if np.isfinite(prev) and H[i, j] <= prev * (1 - lim[j] + 0.003):   # 一字跌停
                    keep.append(o)
                    continue
                sh = p.shares if o["all"] else min(p.shares, _lot(o["shares"]))
                if p.shares - sh < 100:
                    sh = p.shares
                if sh <= 0:
                    continue
                px = op * (1 - slip)
                got = sh * px * (1 - comm - stamp)
                cash += got
                p.cash_in += got
                p.shares -= sh
                fills.append((dates[i], codes[j], "卖出", sh, px, o["why"]))
                p.events.append(f"{dates[i]:%m-%d} 卖{sh}（{o['why']}）")
                if p.shares == 0:
                    closed.append(_summary(p, dates, codes, names, i, o["why"]))
                    del pos[j]
            else:                                           # buy / add
                if np.isfinite(prev) and op >= prev * (1 + lim[j] - 0.003):        # 开盘涨停买不进
                    continue
                px = op * (1 + slip)
                eq = equity_now()
                p = pos.get(j)
                cur_val = (p.shares if p else 0) * px
                room = P["max_weight"] * eq - cur_val
                sh = _lot(min(o["amount"], room, cash / (1 + comm)) / px)
                if sh <= 0:
                    continue
                cost = sh * px * (1 + comm)
                cash -= cost
                if o["side"] == "buy":
                    if p is not None:
                        continue
                    p = Pos(j=j, shares=sh, orig_shares=sh, first_px=px, entry_i=i, atr0=o["atr"],
                            cash_out=cost, stop=px - exit_cfg["atr_mult"] * o["atr"], max_close=px,
                            start_px=o["start_px"])
                    pos[j] = p
                    fills.append((dates[i], codes[j], "买入", sh, px, f"首仓 {o['pct']:.0%}"))
                    p.events.append(f"{dates[i]:%m-%d} 买{sh}@{px:.2f}")
                else:
                    if p is None:
                        cash += cost
                        continue
                    p.shares += sh
                    p.cash_out += cost
                    fills.append((dates[i], codes[j], "加仓", sh, px, o["why"]))
                    p.events.append(f"{dates[i]:%m-%d} 加{sh}（{o['why']}）")
        orders = keep

        # ------------------------------------------------ 2) 收盘：盯市
        for j in range(m):
            if np.isfinite(C[i, j]):
                last_px[j] = C[i, j]
        eq = equity_now()
        curve.append((dates[i], eq, cash, len(pos)))
        pending = {o["j"] for o in orders}

        def sell(p, all_=True, shares=0, why=""):
            orders.append({"side": "sell", "j": p.j, "all": all_, "shares": shares, "why": why})

        def add(p, shares, why):
            if P.get("add_back", True) and shares >= 100:
                orders.append({"side": "add", "j": p.j, "amount": shares * C[i, p.j], "why": why})

        # ------------------------------------------------ 3) 持仓规则
        for j, p in list(pos.items()):
            c = C[i, j]
            if not np.isfinite(c) or j in pending:
                continue
            p.held += 1
            g = gain(p, c)
            p.max_close = max(p.max_close, c)
            if c <= p.start_px:
                sell(p, why="跌到起涨价")
                continue
            if p.stage == 1:
                if np.isfinite(ATR[i, j]):
                    p.stop = max(p.stop, p.max_close - exit_cfg["atr_mult"] * ATR[i, j])
                if g >= P["stage2_gain"]:
                    p.stage, p.s2_i, p.s2_days, p.max_gain = 2, i, 0, g
                    p.events.append(f"{dates[i]:%m-%d} 进入阶段2（+{g:.0%}）")
                else:
                    why = None
                    ma = MA20[i, j]                         # 止损均线（天数由 ma_exit 决定）
                    mode = P.get("ma_exit_mode", "close")
                    if np.isfinite(ma):
                        lvl = ma * (1 - P.get("ma_exit_buffer", 0.03)) if mode == "buffer" else ma
                        p.below = p.below + 1 if c < lvl else 0
                    need = P.get("ma_exit_days", 2) if mode == "consec" else 1
                    wob = exit_cfg.get("weekly_rsi_overbought")
                    if c < p.stop:
                        why = f"跌破{exit_cfg['atr_mult']:g}×ATR移动止损"
                    elif p.below >= need:
                        why = f"跌破{P.get('ma_exit', 20)}日线"
                    elif exit_cfg.get("time_stop_days") and p.held >= exit_cfg["time_stop_days"] and \
                            c - p.first_px < exit_cfg.get("time_stop_atr", 1.0) * p.atr0:
                        why = "时间止损"
                    elif wob and WRSI[i, j] >= wob:
                        if P.get("wrsi_action", "all") == "half":
                            if not p.wrsi_done:
                                p.wrsi_done = True
                                sh = _lot(p.shares * 0.5)
                                p.last_reduce = sh
                                sell(p, False, sh, "周RSI超买减仓50%")
                        else:
                            why = "周RSI超买"
                    if why:
                        sell(p, why=why)
                    continue
            # ---- 阶段 2
            if p.s2_i != i:
                p.s2_days += 1
            p.max_gain = max(p.max_gain, g)
            if not p.over30:
                if p.s2_days <= P["s2_floor_days"] and g < P["s2_floor_gain"]:
                    sell(p, why=f"阶段2：{P['s2_floor_days']}天内跌回{P['s2_floor_gain']:.0%}以下")
                elif p.max_gain - g >= P["s2_pullback"]:
                    sell(p, why=f"阶段2：涨幅回落{P['s2_pullback'] * 100:.0f}个点")
                elif g > P["s2_target"]:
                    p.over30 = True
                    _freeze(p, c)
                    sh = _lot(p.shares * 0.25)
                    p.last_reduce = sh
                    sell(p, False, sh, f"涨幅超{P['s2_target']:.0%}减仓25%")
                elif p.s2_days >= P["s2_target_days"]:
                    sell(p, why=f"阶段2：{P['s2_target_days']}天没涨到{P['s2_target']:.0%}")
                elif g >= P["s2_reduce_lo"] and not p.r2530:
                    p.r2530 = True
                    _freeze(p, c)
                    sh = _lot(p.shares * 0.5)
                    p.last_reduce = sh
                    sell(p, False, sh, f"涨幅{g:.0%}减仓50%")
                continue
            # 超过 30% 以后
            if c > p.top * (1 + P["renew_high"]):
                _freeze(p, c, renew=True)
            if not p.pb_done and p.max_gain - g >= P["s2_pullback"]:
                p.pb_done = True
                sh = _lot(min(p.orig_shares * 0.25, p.shares))
                p.last_reduce = sh
                sell(p, False, sh, "利润回落5个点减原持仓25%")
                continue
            lv = {x: p.top - x * (p.top - p.base) for x in P["retrace"]}
            r33, r50, r66 = P["retrace"]
            done = False
            for x, act in ((r33, "33"), (r50, "50")):
                st = p.lv.setdefault(act, {"touch": None, "cnt": 0, "done": False})
                if st["done"]:
                    continue
                if st["touch"] is None:
                    if L[i, j] <= lv[x] * (1 + P["touch_tol"]):
                        st["touch"] = i
                    else:
                        continue
                if c < lv[x] * (1 - P["break_tol"]):
                    st["done"] = True
                    sell(p, False, _lot(p.shares * 0.25), f"跌破回撤{act}%减仓25%")
                    if act == "50":
                        p.in5066, p.cnt66 = True, 0
                    done = True
                    break
                st["cnt"] += 1
                if st["cnt"] >= P["confirm_days"]:
                    st["done"] = True
                    if act == "33":
                        add(p, p.last_reduce, "回撤33%企稳买回")
                    else:
                        add(p, _lot(p.shares * 0.5), "回撤50%企稳加仓50%")
                    done = True
                    break
            if done:
                continue
            if p.in5066:
                if c < lv[r66] * (1 - P["break_tol"]):
                    sell(p, why="跌破回撤66%清仓")
                    continue
                p.cnt66 += 1
                if p.cnt66 >= P["confirm_days"] and not p.add66:
                    p.add66 = True
                    add(p, _lot(p.shares * 0.5), "回撤50%~66%企稳加仓50%")

        # ------------------------------------------------ 4) 新信号（加仓已在前面排队，优先）
        if i < n - 1:
            reserved = sum(o.get("amount", 0) for o in orders if o["side"] == "add")
            cand = [j for j in np.nonzero(BUY[i])[0] if j not in pos and j not in pending]
            cand.sort(key=lambda j: (-SCORE[i, j], rng.random()))
            free = cash - reserved
            for j in cand:
                c, a = C[i, j], ATR[i, j]
                if not (np.isfinite(c) and a > 0):
                    continue
                pct = P["risk_pct"] / (3 * a / c)
                pct = min(max(pct, P["first_min"]), P["first_max"])
                if not MKT[i]:
                    pct = P["weak_market_first"]
                amt = pct * eq
                if free < 0.8 * amt or amt < 100 * c:     # 钱不够一个完整首仓就不开，避免零碎小仓
                    continue
                amt = min(amt, free)
                lo = LOW5[i, j]
                sp = min(max(lo, c - 3 * a), c - 1 * a) if np.isfinite(lo) else c - 3 * a
                orders.append({"side": "buy", "j": j, "amount": amt, "atr": a, "pct": pct, "start_px": sp})
                free -= amt

    for j, p in pos.items():                               # 期末未平仓
        closed.append(_summary(p, dates, codes, names, n - 1, "未平仓", last_px[j]))
    eq = pd.DataFrame(curve, columns=["date", "equity", "cash", "n"]).set_index("date")
    fl = pd.DataFrame(fills, columns=["date", "code", "action", "shares", "price", "reason"])
    fl["name"] = fl["code"].map(names)
    return eq, fl, pd.DataFrame(closed)


def _freeze(p: Pos, c: float, renew: bool = False):
    """固定（或创新高后重算）回撤位：底 = 摊薄成本，顶 = 最高收盘。"""
    if p.top is not None and not renew:
        return
    p.top = max(p.max_close, c)
    p.base = (p.cash_out - p.cash_in) / max(p.shares, 1)
    p.lv = {}
    p.in5066, p.cnt66, p.add66 = False, 0, False


def _summary(p: Pos, dates, codes, names, i, why, mark=None):
    val = p.shares * mark if mark is not None and np.isfinite(mark) else 0.0
    pnl = p.cash_in + val - p.cash_out
    return {"code": codes[p.j], "name": names.get(codes[p.j], ""), "entry": dates[p.entry_i], "exit": dates[i],
            "days": p.held, "invested": p.cash_out, "pnl": pnl, "ret": pnl / p.cash_out if p.cash_out else np.nan,
            "max_gain": p.max_gain if p.stage == 2 else (p.max_close / p.first_px - 1),
            "stage2": p.stage == 2, "reason": why, "events": "；".join(p.events)}
