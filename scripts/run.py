"""每小时运行一次：拉实时行情 → 计算指标 → 选股 + 检查持仓 → 写报告。

收盘后（15:00 以后）那一次还会把当天日线存进 data/，并更新股票列表、复权因子、行业。
GitHub 的定时常晚几十分钟到几个小时：18:00 以后、第二天 8:30 以前、周末和休市日才来的，先看最近一个交易日结算没有，
没结算就当场补（收盘价不会再变，补出来和 15:00 结算的一样），已经结算过就直接退出。

用法：
    python scripts/run.py            # 自动判断盘中 / 收盘
    python scripts/run.py --force    # 忽略时间检查（测试用）
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from datetime import time as dtime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from screener import abc_rules, anchor, duli, freeze, fundpanel, jingshui, machine, paper, repair, score, simple, site_data, sources, store, strategy, tape, valuation  # noqa: E402

REPORTS = ROOT / "reports"


def load_cfg() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def load_holdings() -> tuple[list[dict], float | None]:
    p = ROOT / "holdings.yaml"
    if not p.exists():
        return [], None
    y = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    hs = []
    for h in y.get("holdings") or []:
        if not h or not h.get("code"):
            continue
        h = dict(h)
        h["code"] = sources.norm_code(h["code"])
        hs.append(h)
    return hs, y.get("capital")


# ------------------------------------------------------------------ 当天K线

def today_bars(q: pd.DataFrame, factors: pd.DataFrame, today: pd.Timestamp):
    """把实时行情（不复权）换算成后复权K线；顺便算出新的复权因子（处理今天除权的股票）。"""
    f = factors.set_index("code")
    qt = q[(q["volume"] > 0) & (q["price"] > 0)].set_index("code")
    qt = qt[qt.index.isin(f.index)]
    f = f.reindex(qt.index)
    last_raw = f["raw_close"]
    fac = f["factor"].copy()
    exright = (pd.to_datetime(f["last_date"]) < today) & \
        ((qt["prev_close"] - last_raw).abs() / last_raw > 0.0005)
    fac[exright] = fac[exright] * last_raw[exright] / qt.loc[exright, "prev_close"]
    bars = pd.DataFrame({
        "date": today, "code": qt.index,
        "open": (qt["open"] * fac).values, "high": (qt["high"] * fac).values,
        "low": (qt["low"] * fac).values, "close": (qt["price"] * fac).values,
        "volume": qt["volume"].values,
    })
    new_fac = pd.DataFrame({"code": qt.index, "factor": fac.values, "raw_close": qt["price"].values,
                            "last_date": today})
    return bars, new_fac, int(exright.sum())


# ------------------------------------------------------------------ 融资余额 / 资金流（只查候选股）

def margin_change(dates: list[pd.Timestamp], days: int) -> tuple[pd.Series, str]:
    """最近一个有数据的交易日 vs 往前 days 个交易日的融资余额变化率。"""
    dead = set()   # 本次运行中已经失败过的接口不再重试

    def fetch(d):
        parts = []
        for fn in (sources.sse_margin, sources.szse_margin):
            if fn in dead:
                continue
            try:
                parts.append(fn(d.date()))
            except Exception:
                dead.add(fn)
        parts = [p for p in parts if not p.empty]
        return pd.concat(parts).set_index("code")["rzye"] if parts else pd.Series(dtype=float)

    for i in range(1, 4):
        if len(dates) < i + days:
            break
        d1, d0 = dates[-i], dates[-i - days]
        a = fetch(d1)
        if a.empty:
            continue
        b = fetch(d0)
        if b.empty:
            continue
        return (a / b.reindex(a.index) - 1).dropna(), f"{d0:%m-%d}→{d1:%m-%d}"
    return pd.Series(dtype=float), "无数据"


# ------------------------------------------------------------------ 报告

def fmt(x, nd=2, pct=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x * 100:.{nd}f}%" if pct else f"{x:.{nd}f}"


def md_table(rows: list[dict]) -> str:
    if not rows:
        return "（无）\n"
    cols = list(rows[0].keys())
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out) + "\n"


def overdue(now, decided: str) -> str | None:
    """非交易时段才来的定时：最近一个交易日还没结算，就返回它的日期。
    工作日 8:30 到收盘之间不补：这时行情可能已经换成新的一天，昨天的收盘价、成交量取不到了。"""
    if now.weekday() < 5 and dtime(8, 30) <= now.time() < dtime(15, 0):
        return None
    try:
        q = sources.quotes([load_cfg()["market"]["index"]])
        day = f"{q['dt'].iloc[0]:%Y-%m-%d}"
    except Exception as e:
        print("行情日期没取到：", e)
        return None
    return day if decided < day else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-save", action="store_true", help="收盘模式也不写 data/（测试用）")
    args = ap.parse_args()

    cfg = load_cfg()
    now = sources.now_bj()
    today = pd.Timestamp(now.date())
    decided = paper.load().get("decided") or ""
    if not args.force and (now.weekday() >= 5 or not (dtime(9, 25) <= now.time() <= dtime(18, 0))):
        late = overdue(now, decided)
        if not late:
            print(f"{now:%Y-%m-%d %H:%M} 非交易时段，跳过（已结算到 {decided}）")
            return 0
        print(f"{now:%Y-%m-%d %H:%M} 不在交易时段，但 {late} 还没结算，现在补")
    mode = "close" if now.time() >= dtime(15, 0) else "intraday"

    uni = store.read_meta("universe")
    factors = store.read_meta("factors")
    industry = store.read_meta("industry")
    idx_hist = store.read_meta("index")
    holdings, capital = load_holdings()
    hold_codes = [h["code"] for h in holdings]
    index_code = cfg["market"]["index"]
    show_codes = [x["quote"] for x in cfg["market"].get("show", []) if x["quote"] != index_code]

    # 复权因子表里近一个月还有价格的也一起问：股票列表万一缺了，不至于连行情都不去取
    lately = factors.loc[pd.to_datetime(factors["last_date"]) >= today - pd.Timedelta(days=45), "code"]
    codes = sorted(set(uni["code"]) | set(lately) | set(hold_codes))
    q = sources.quotes(codes + [index_code] + show_codes)
    if q.empty:
        print("行情请求失败")
        return 1
    # 夜里或休市日：强制运行，或者最近一个交易日还没结算，就按那天的收盘生成（同一天已经结算过的不会重复结算）
    qd = q["dt"].dt.normalize()
    last_q = qd.mode().iloc[0]
    if last_q < today and (args.force or (decided < f"{last_q:%Y-%m-%d}" and qd.max() == last_q)):      # 已经有股票是新一天的行情，就不能再当昨天收盘
        today, mode = last_q, "close"
        print(f"今天没有行情，按 {today:%Y-%m-%d} 收盘重新生成")
    # 收盘模式：等收盘集合竞价结果出来（多数行情时间 ≥ 15:00），最多等 3 分钟
    if mode == "close":
        for _ in range(6):
            qt = q[q["dt"].dt.normalize() == today]
            if len(qt) and (qt["dt"].dt.time >= dtime(15, 0)).mean() > 0.8:
                break
            print("等待收盘行情…", flush=True)
            time.sleep(30)
            q = sources.quotes(codes + [index_code] + show_codes)
        else:
            print("等了 3 分钟，多数股票还没有收盘价：这次按盘中处理，不保存、不结算，留给下一次运行")
            mode = "intraday"
    q_today = q[q["dt"].dt.normalize() == today]
    if len(q_today) < 0.5 * len(q):
        print(f"{today.date()} 不是交易日（行情日期不是今天），跳过")
        return 0
    names = q.set_index("code")["name"]

    # ---- 补漏：如果之前某个交易日收盘那次没跑成，先把缺的日线补上（见 screener/repair.py）
    missing, unsure = [], []
    try:
        recent = sources.index_history((today - pd.Timedelta(days=30)).date().isoformat())
        recent = recent[recent["date"] < today]
        if not recent.empty:
            ih = idx_hist.copy()
            ih["date"] = pd.to_datetime(ih["date"])
            idx_hist = (pd.concat([ih, recent]).drop_duplicates("date", keep="last")
                        .sort_values("date").reset_index(drop=True))
            lasts = pd.to_datetime(factors["last_date"])
            missing = [d for d in recent["date"] if d > lasts.max()]
            yclose = q_today.set_index("code")["prev_close"]
            if missing and not args.no_save:
                print("有交易日没存上日线，现在补（约 15 分钟）：", [f"{d:%Y-%m-%d}" for d in missing], flush=True)
                keep_real = {x["code"] for b in paper.load()["books"].values() for k in ("positions", "pending_buys", "pending_sells") for x in b[k]} | set(simple.load()["list"])
                factors, unsure = repair.fill(missing, today, yclose, full=keep_real)
                store.write_meta("index", idx_hist)
            # 个别股票缺了前几天（没取到行情，或停牌）：先查清，不能把"漏了一天的涨跌"当成除权去改因子
            fi = factors.set_index("code")
            gap = [c for c in fi.index[pd.to_datetime(fi["last_date"]) < recent["date"].max()] if yclose.get(c, 0) > 0]
            if gap and not args.no_save:
                try:
                    factors, more = repair.fill(recent["date"], today, yclose, codes=gap)
                except Exception as e:
                    print("个别股票补漏失败：", e)
                    more = gap
                unsure = [*unsure, *more]
            if unsure:
                print(f"{len(unsure)} 只股票前几天的数据补不上，今天先不处理：", unsure[:10])
                q_today = q_today[~q_today["code"].isin(set(unsure))]
    except Exception as e:
        print("补漏检查失败：", e)
        if missing and not args.no_save:                 # 整天的日线没补上就往下算，信号和复权都会错；停在这里，网页保留上一次的
            print("::error::漏掉的日线没有补上，这次不更新，等下一次运行再试")
            return 1

    # ---- 历史 + 今天
    bars, new_fac, n_ex = today_bars(q_today[q_today["code"] != index_code], factors, today)
    hist = store.load_daily(today - pd.Timedelta(days=620),
                            factor=new_fac.set_index("code")["factor"].combine_first(factors.set_index("code")["factor"]))
    hist = hist[hist["date"] < today]
    df = pd.concat([hist, bars], ignore_index=True)
    w = strategy.to_wide(df)

    iq = q_today[q_today["code"] == index_code]
    idx_close = idx_hist.set_index("date")["close"].astype(float)
    idx_close = idx_close[idx_close.index < today]
    if not iq.empty:
        idx_close.loc[today] = float(iq["price"].iloc[0])
    idx_close = idx_close.sort_index()

    fac_now = new_fac.set_index("code")["factor"].combine_first(factors.set_index("code")["factor"])

    cf = w["close"].ffill()
    ret20 = (cf / cf.shift(20) - 1).tail(3)
    ind_map = industry.set_index("code")["industry"] if not industry.empty else pd.Series(dtype=str)
    ind_rank = strategy.industry_rank(ret20, ind_map)

    broken = []                               # 收盘时哪些信号没算出来。有的话就不结算：宁可晚一会儿，也不能把"没算出来"当成"没有信号"
    # 基本面（实盘：已公布即用）与相对强度
    fcfg = cfg.get("fundamental", {})
    qfq = w["close"] / fac_now.reindex(w["close"].columns).values
    try:
        fund = fundpanel.build(w["close"].index, list(w["close"].columns), qfq, cfg, live=True)
        extras = fundpanel.live_extras(list(w["close"].columns), cfg)
        finfo = fundpanel.latest_info(cfg)
    except Exception as e:
        print("基本面数据读取失败：", e)
        broken.append("基本面")
        fund, extras, finfo = {}, {}, pd.DataFrame()
    rsr = strategy.rs_rank(w["close"], cfg.get("strength", {}).get("rs_days", 120))
    res = strategy.compute(w, names=names, factor=fac_now, idx_close=idx_close, cfg=cfg, ind_rank=ind_rank,
                           rs_rank=rsr, fund=fund)
    mkt = strategy.market_state(idx_close, cfg["market"]["weekly_ma"]).iloc[-1]

    # 展示用的几个指数（上证指数、深证成指、沪深300）：历史取同花顺（取不到用腾讯），今天用实时行情
    indices = []
    for x in cfg["market"].get("show", []):
        try:
            if x["quote"] == index_code:
                s_ = idx_close.copy()
            else:
                try:
                    h_ = sources.ths_kline(x["ths"], "00", (today - pd.Timedelta(days=900)).date().isoformat())
                except Exception as e:                    # 同花顺偶尔 502：改用腾讯的，免得页头少一个指数
                    print(f"{x['name']} 同花顺取不到（{e}），改用腾讯")
                    h_ = sources.raw_history(x["quote"], 640)
                s_ = h_.set_index("date")["close"].astype(float)
                s_.index = pd.to_datetime(s_.index)
                s_ = s_[s_.index < today]
                xq = q_today[q_today["code"] == x["quote"]]
                if not xq.empty:
                    s_.loc[today] = float(xq["price"].iloc[0])
                s_ = s_.sort_index()
            ms = strategy.market_state(s_, cfg["market"]["weekly_ma"]).tail(500)
            xq = q[q["code"] == x["quote"]]
            pc_ = float(xq["prev_close"].iloc[0]) if not xq.empty else float(ms["close"].iloc[-2])
            indices.append({"name": x["name"], "code": x["quote"], "close": float(ms["close"].iloc[-1]),
                            "ma_w": float(ms["ma_w"].iloc[-1]), "ok": bool(ms["ok"].iloc[-1]),
                            "chg": float(ms["close"].iloc[-1]) / pc_ - 1 if pc_ else None,
                            "series": [[d.strftime("%Y-%m-%d"), round(float(r["close"]), 2),
                                        None if r["ma_w"] != r["ma_w"] else round(float(r["ma_w"]), 2)]
                                       for d, r in ms.iterrows()]})
        except Exception as e:
            print(f"{x['name']} 指数获取失败：", e)
    last = w["close"].index[-1]

    def at(name, code):
        fr = res[name]
        return fr.at[last, code] if code in fr.columns else np.nan

    mult = cfg["exit"]["atr_mult"]
    qi = q.set_index("code")
    dates = list(w["close"].index[w["close"].index < today])

    # ---- 总分（全市场页，只供参考，不参与任何策略的买卖）
    scores = None
    try:
        scores = score.score(score.factors(w, qfq, fund, cfg, live=True), res["filt"], last)
    except Exception as e:
        print("总分计算失败：", e)

    # ---- 候选
    buy_codes = [c for c in res["buy"].columns if bool(res["buy"].at[last, c])]
    watch_codes = [c for c in res["watch"].columns if bool(res["watch"].at[last, c])]
    pledge = extras.get("pledge", pd.Series(dtype=float))
    bad = set()
    if fcfg.get("pledge_filter") and not pledge.empty:      # 质押只有最新数据，只在实盘过滤
        bad = set(pledge[pledge > fcfg.get("pledge_max", 0.5)].index)
        buy_codes = [c for c in buy_codes if c not in bad]
        watch_codes = [c for c in watch_codes if c not in bad]
    # 标准 A/B/C
    strat = {}
    for k in cfg.get("strategies", {}):
        bk, wk = f"buy_{k}", f"watch_{k}"
        if bk not in res or cfg["strategies"][k].get("live", True) is False:
            continue
        strat[k] = ([c for c in res[bk].columns if bool(res[bk].at[last, c]) and c not in bad],
                    [c for c in res[wk].columns if bool(res[wk].at[last, c]) and c not in bad])
    abc_out = None                          # A/B/C：形态之后再看环境、筛一遍、按优先顺序取前几只
    try:
        abc_out = abc_rules.today(res, abc_rules.factors(w, qfq, fund, live=True), idx_close, cfg, exclude=bad)
        strat.update({k: (v["buy"], v["watch"]) for k, v in abc_out.items() if k in strat})
    except Exception as e:
        print("A/B/C 名单计算失败：", e)
        broken.append("A/B/C")
        strat = {k: ([], []) for k in strat}

    # 扭亏名单：财报扭亏（基础过滤内）+ 业绩预告扭亏
    turn_codes = []
    if res.get("turnaround") is not None:
        turn_codes = [c for c in res["turnaround"].columns if bool(res["turnaround"].at[last, c])]
    ft = extras.get("forecast_turn", pd.DataFrame())
    fc_codes = [c for c in (ft["code"].tolist() if not ft.empty else [])
                if c in res["base_filt"].columns and bool(res["base_filt"].at[last, c])]
    notes = []
    if not bool(mkt["ok"]) and cfg["market"]["weak_action"] == "block":
        notes.append("大盘弱势且设置为 block：不出买入信号。")
        buy_codes = []
        strat = {k: ([], wl) for k, (_, wl) in strat.items()}

    extra_codes = list(dict.fromkeys(buy_codes + [c for b, _ in strat.values() for c in b] + hold_codes))
    mchg, mlabel = (margin_change(dates, cfg["score"]["margin_days"]) if extra_codes
                    else (pd.Series(dtype=float), "-"))
    flows = {}
    for c in extra_codes[:60]:
        flows[c] = sources.eastmoney_flow(c, cfg["score"]["flow_days"])
    if extra_codes and all(v is None for v in flows.values()):
        notes.append("东方财富资金流接口这次没取到数据。")
    if extra_codes and mchg.empty:
        notes.append("融资余额这次没取到数据。")

    def raw(x, code):
        return x / fac_now.get(code, np.nan)

    buy_rows = []
    for c in buy_codes:
        p = qi.at[c, "price"]
        atr_raw = raw(at("atr", c), c)
        m = mchg.get(c, np.nan)
        fl = flows.get(c)
        tot = float(scores["total"].get(c, np.nan)) if scores is not None else np.nan
        stop = p - mult * atr_raw
        sh = ""
        if capital and atr_raw > 0:
            sh = int(capital * cfg["risk"]["risk_per_trade"] / (mult * atr_raw) // 100 * 100)
        buy_rows.append({
            "_s": -1 if np.isnan(tot) else tot, "代码": c, "名称": names.get(c, ""), "现价": fmt(p),
            "涨跌": fmt(qi.at[c, "price"] / qi.at[c, "prev_close"] - 1, 2, True),
            "5日最低RSI": fmt(res["rsi"][c].tail(5).min(), 1), "底背离": "是" if at("div", c) else "",
            "量比": fmt(w["volume"].at[last, c] / at("vol_ma", c), 2),
            "距20周线": fmt(w["close"].at[last, c] / at("ma_w", c) - 1, 1, True),
            "行业": ind_map.get(c, "-"), "行业排名": fmt(at("ind_rank", c), 0, True),
            "跑赢大盘": "是" if at("rs_ok", c) else "",
            "融资5日": fmt(m, 1, True), "主力净流入(万)": fmt(fl / 1e4, 0) if fl is not None else "-",
            "总分": fmt(tot, 0), "止损价": fmt(stop), **({"建议股数": sh} if capital else {}),
        })
    buy_rows.sort(key=lambda r: -r["_s"])
    for r in buy_rows:
        r.pop("_s")

    watch_rows = []
    for c in watch_codes:
        watch_rows.append({
            "_s": (float(scores["total"].get(c, -1)) if scores is not None else -1, at("ret20", c)), "代码": c, "名称": names.get(c, ""),
            "现价": fmt(qi.at[c, "price"]), "5日最低RSI": fmt(res["rsi"][c].tail(5).min(), 1),
            "底背离": "是" if at("div", c) else "", "DIF-DEA": fmt(at("dif", c) - at("dea", c), 3),
            "行业": ind_map.get(c, "-"), "跑赢大盘": "是" if at("rs_ok", c) else "",
        })
    watch_rows.sort(key=lambda r: (-r["_s"][0], -(r["_s"][1] if not np.isnan(r["_s"][1]) else -9)))
    watch_rows = watch_rows[:30]
    for r in watch_rows:
        r.pop("_s")

    # 标准 A/B/C 的名单（已按优先顺序排好）
    strat_rows = {}
    for k, (bl, wl) in strat.items():
        info = {x["code"]: x for x in (abc_out or {}).get(k, {}).get("rows", [])}

        def abc_row(c):
            x = info.get(c, {})
            p = qi.at[c, "price"]
            return {"顺序": x.get("rank", "-"), "代码": c, "名称": names.get(c, ""), "行业": ind_map.get(c, "-"), "现价": fmt(p),
                    "涨跌": fmt(p / qi.at[c, "prev_close"] - 1, 2, True), "20日波动": fmt(x.get("vol", np.nan), 2, True),
                    "日均换手": fmt(x.get("turnover", np.nan), 2, True), "市净率": fmt(x.get("pb", np.nan)),
                    "流通市值(亿)": fmt(x.get("float_mv", np.nan) / 1e8, 0)}
        strat_rows[k] = ([abc_row(c) for c in bl], [abc_row(c) for c in wl])

    # ---- 持仓股
    hold_rows, alerts = [], []
    for h in holdings:
        c = h["code"]
        nm = names.get(c, "")
        if c not in w["close"].columns or c not in qi.index:
            hold_rows.append({"代码": c, "名称": nm, "现价": "无数据"})
            continue
        p = float(qi.at[c, "price"])
        atr_raw = raw(at("atr", c), c)
        cost = h.get("cost")
        buy_date = pd.Timestamp(h["buy_date"]) if h.get("buy_date") else None
        series = w["close"][c].dropna()
        since = series[series.index >= buy_date] if buy_date is not None else series.tail(20)
        hi = raw(since.max(), c) if len(since) else p
        trail = hi - mult * atr_raw
        init = cost - mult * atr_raw if cost else np.nan
        stop = np.nanmax([trail, init])
        held = int((series.index > buy_date).sum()) if buy_date is not None else None
        msgs = []
        if p <= stop:
            msgs.append(f"跌破止损 {stop:.2f}")
        if at("death", c):
            msgs.append("日线MACD死叉")
        if at("wrsi", c) >= cfg["exit"]["weekly_rsi_overbought"]:
            msgs.append(f"周RSI {at('wrsi', c):.0f} 超买")
        if at("rsi", c) >= cfg["exit"]["daily_rsi_overbought"]:
            msgs.append(f"日RSI {at('rsi', c):.0f} 超买（提示）")
        if not (w["close"].at[last, c] > at("ma_w", c)):
            msgs.append("跌破20周均线")
        if held is not None and cost and held >= cfg["exit"]["time_stop_days"] and \
                p - cost < cfg["exit"]["time_stop_atr"] * atr_raw:
            msgs.append(f"持有{held}天涨幅不足1×ATR（时间止损）")
        if msgs:
            alerts.append(f"- **{c} {nm}**：" + "；".join(msgs))
        macd_state = "金叉" if at("dif", c) > at("dea", c) else "死叉"
        hold_rows.append({
            "代码": c, "名称": nm, "现价": fmt(p), "涨跌": fmt(p / qi.at[c, "prev_close"] - 1, 2, True),
            "成本": fmt(cost) if cost else "-", "盈亏": fmt(p / cost - 1, 2, True) if cost else "-",
            "市值": fmt(p * h["shares"], 0) if h.get("shares") else "-",
            "周线趋势": "向上" if at("trend", c) else "否", "日RSI": fmt(at("rsi", c), 0),
            "周RSI": fmt(at("wrsi", c), 0), "MACD": macd_state, "止损价": fmt(stop),
            "行业": ind_map.get(c, "-"), "行业排名": fmt(at("ind_rank", c), 0, True),
            "融资5日": fmt(mchg.get(c, np.nan), 1, True),
            "主力净流入(万)": fmt(flows[c] / 1e4, 0) if flows.get(c) is not None else "-",
        })

    # ---- 压舱石（低换手蓝筹组合）及小资金版（5 只）
    anchor_out = None
    anchor_lists = {}
    try:
        A = cfg["anchor"]
        ranks = anchor.scores(w, qfq, fund, res["amt20"], names, cfg)
        prices = qi["price"]

        def anchor_view(small: bool) -> dict:
            AV = dict(A, **(A.get("small", {}) if small else {}))
            path = anchor.STATE_SMALL if small else anchor.STATE
            st = anchor.load_state(path)
            if (mode == "close" or not st.get("last_rebalance")) and not args.no_save \
                    and anchor.should_rebalance(st, today, cfg):
                st = anchor.rebalance(st, ranks, today, prices, names, cfg, small=small)
                print(f"{AV['name']}调仓：买入 {len(st['buys'])} 只，卖出 {len(st['sells'])} 只")
            anchor_lists["anchor_small" if small else "anchor"] = [h["code"] for h in st.get("holdings", [])]
            hold_rows = []
            for h in st.get("holdings", []):
                c = h["code"]
                p = float(prices.get(c, np.nan))
                rk = int(ranks.at[c, "rank"]) if c in ranks.index else None
                hold_rows.append({
                    "code": c, "name": names.get(c, ""), "industry": ind_map.get(c, ""), "price": p,
                    "chg": p / float(qi.at[c, "prev_close"]) - 1 if c in qi.index else None,
                    "since": h["since"], "entry": h.get("entry_price"),
                    "ret": p / h["entry_price"] - 1 if h.get("entry_price") and h["entry_price"] == h["entry_price"] else None,
                    "rank": rk, "turnover": float(ranks.at[c, "turnover"]) if c in ranks.index else None,
                    "warn": rk is None or rk > AV["keep_rank"]})
            nxt = pd.Timestamp(st.get("last_rebalance") or today) + pd.Timedelta(days=max(1, 7 * A.get("every_weeks", 1) - 4))
            while nxt.weekday() != A["rebalance_weekday"]:
                nxt += pd.Timedelta(days=1)
            return {
                "name": AV["name"], "hold": AV["hold"], "keep_rank": AV["keep_rank"], "window": A["window"],
                "last_rebalance": st.get("last_rebalance"), "next_rebalance": f"{nxt:%Y-%m-%d}",
                "holdings": hold_rows,
                "buys": [{"code": c, "name": names.get(c, ""), "price": float(prices.get(c, np.nan))} for c in st.get("buys", [])],
                "sells": [{"code": x["code"], "name": names.get(x["code"], ""), "price": float(prices.get(x["code"], np.nan)),
                           "since": x.get("since"), "ret": float(prices.get(x["code"], np.nan)) / x["entry_price"] - 1
                           if x.get("entry_price") else None} for x in st.get("sells", [])],
                "top": [{"code": c, "name": names.get(c, ""), "rank": int(r["rank"]), "turnover": float(r["turnover"])}
                        for c, r in ranks.head(AV["keep_rank"]).iterrows()],
                "history": anchor.history(anchor.HIST_SMALL if small else anchor.HIST),
            }
        anchor_out = anchor_view(False)
        if A.get("small"):
            anchor_out["small"] = anchor_view(True)
        anchor_out = paper.clean(anchor_out)
    except Exception as e:
        print("压舱石计算失败：", e)
        broken.append("压舱石")

    # ---- 静水回踩（因子池前 10% 里的回踩信号）
    js_out, js_buy, js_watch = None, [], []
    try:
        J = cfg["jingshui"]
        pl = jingshui.pool(w, qfq, fund, res, names, cfg)
        js_buy, js_watch = jingshui.signals(res, pl, cfg, exclude=bad)
        inp = pl[pl["in_pool"]]
        js_out = {"name": J["name"], "pool_pct": J["pool_pct"], "universe": int(len(pl)), "pool_size": int(len(inp)),
                  "buy": js_buy, "watch": js_watch,
                  "pool": [{"code": c, "rank": int(r["rank"]), "score": float(r["score"]), "vol20": float(r["vol20"]),
                            "turn20": float(r["turn20"]), "pb": float(r["pb"]) if r["pb"] == r["pb"] else None}
                           for c, r in inp.iterrows()]}
        js_out = paper.clean(js_out)
    except Exception as e:
        print("静水回踩计算失败：", e)
        broken.append("静水回踩")

    # ---- 简单做法（同一个因子池，不挑买点，每 4 周按排名换一次）
    sp = simple.load()
    try:
        if mode == "close" and not args.no_save:
            sp = simple.update(sp, today, pl, fund, cfg)
    except Exception as e:
        print("简单做法计算失败，沿用上次的名单：", e)
    anchor_lists["simple"] = sp["list"]

    # ---- 新做法（2026-12-24 加，只进纸上账户和测试区）：防火门、机器选股、黄金和标普500和国债 ETF。
    # 三样各管各的：一样算不出来，只影响用到它的新账户，不影响另外两样，更不耽误原来的账户结算
    extra, new_out, etf, etf_fac, gate = {}, {}, pd.DataFrame(), pd.Series(dtype=float), None
    keep, E_ = mode == "close" and not args.no_save, cfg["paper"]["plan"]["extra"]["etf"]
    try:
        if keep:
            valuation.update(today, valuation.median_pb(w["close"], qfq))
        gate = valuation.state(today, not bool(mkt["ok"]))
        door = valuation.door(sp["last_rebalance"], gate["shut"], save=keep)
        extra["FD"] = [machine.CASH] if door["shut"] else sp["list"]
        new_out |= {"gate": gate, "door": door}
    except Exception as e:
        print("新做法计算失败（防火门）：", e)
    try:
        ml = machine.load()
        if keep and gate:                                       # 不知道门是开是关，就先不换名单，下次再试
            ml = machine.update(ml, today, list(pl.index), w, qfq, fund, cfg, gate["shut"])
        extra["ML"] = machine.signal(ml)
        new_out["machine"] = {"last": ml["last_rebalance"], "next": machine.next_date(ml, cfg), "shut": ml.get("shut"), "pool": ml.get("pool"), "list": ml["list"]}
    except Exception as e:
        print("新做法计算失败（机器选股）：", e)
    try:
        x_ = sources.quotes(list(E_)).set_index("code")
        x_.loc[x_["dt"].dt.normalize() != today, "volume"] = 0  # 行情还是以前日期的：当天不算有成交
        for c, r in x_.iterrows():                              # ETF 分红、拆分：昨收和上次记的收盘价对不上，就是除权
            d0, f0, p0 = tape.last_factor(c)
            ex = d0 == f"{dates[-1]:%Y-%m-%d}" and p0 and r["prev_close"] > 0 and abs(p0 / r["prev_close"] - 1) > 0.002
            etf_fac[c] = f0 * p0 / r["prev_close"] if ex else f0
        etf = x_
        extra["ETF"] = list(etf.index)
        new_out["etf"] = [{"code": c, "name": E_[c], "price": float(r["price"]), "chg": float(r["price"] / r["prev_close"] - 1), "fac": float(etf_fac[c])} for c, r in etf.iterrows()]
    except Exception as e:
        print("新做法计算失败（ETF 行情）：", e)
    new_out = paper.clean(new_out)

    # ---- 独立思考（大盘恐慌时买"业绩改善 + 前期跌得多"的股票）
    dl_out, dl_buy = None, []
    try:
        dl = duli.scan(w, qfq, fund, names, inp.index, ind_map, cfg)
        J2 = cfg["duli"]
        dl_buy = dl["order"] if dl["signal"] else []
        pick = set(dl["order"][:J2["buy"]])
        dl_out = paper.clean({
            "name": J2["name"], "ndt": dl["ndt"], "need": dl["need"], "m5": dl["m5"], "drop5": dl["drop5"], "signal": dl["signal"], "buy_n": J2["buy"],
            "hold_days": J2["hold_days"], "universe": dl["universe"], "eligible": dl["eligible"], "series": dl["series"],
            "rounds": [{"date": f"{d:%Y-%m-%d}", "ndt": dict(dl["series"])[f"{d:%Y-%m-%d}"]} for d in dl["rounds"]],
            "cand": [{"code": c, "rank": int(r["rank"]), "order": dl["order"].index(c) + 1, "pick": c in pick,
                      "score": float(r["score"]), "imp": float(r["imp"]), "dedt": float(r["dedt"]) / 1e8,
                      "yoy": float(r["yoy"]) / 1e8, "period": f"{r['period']:%Y-%m-%d}" if r["period"] == r["period"] else None,
                      "d20": float(r["d20"]), "d60": float(r["d60"]), "fmv": float(r["fmv"]) / 1e8, "pe": float(r["pe"])}
                     for c, r in dl["cand"].iterrows()]})
    except Exception as e:
        print("独立思考计算失败：", e)
        broken.append("独立思考")

    # ---- 纸上交易：收盘结算，记录每个池子的盈亏
    paper_out = None
    try:
        st = paper.load()
        day = f"{today:%Y-%m-%d}"
        ctx = {"close": w["close"], "idx": idx_close, "ind_map": ind_map, "names": names,
               "forecast": fundpanel._read("forecast"), "trade_days": w["close"].index}
        if mode == "close" and not args.no_save and st.get("settled") != day:
            lists = {"jingshui": js_buy, "duli": dl_buy, **{k: [r["代码"] for r in rows] for k, (rows, _) in strat_rows.items()}}
            if not anchor_lists.get("anchor") or not anchor_lists.get("simple"):
                broken.append("压舱石或简单做法的名单是空的")
            if iq.empty:
                broken.append("沪深300 没有行情")
            silent = set(lately) - set(q["code"])                    # 停牌的也会有回应，没回应才是真的没取到
            if len(silent) > 20:              # 缺得多了，跌停家数、排名都会算错
                broken.append(f"{len(silent)} 只股票没有取到行情")
            need = paper.needed(st, lists, anchor_lists)
            lost = sorted(need - set(q["code"]))
            if lost:                          # 批量没取到的，单独再问一次
                q2 = sources.quotes(lost)
                if not q2.empty:
                    qi = pd.concat([qi, q2.set_index("code")])
                    lost = sorted(set(lost) - set(q2["code"]))
            if lost:
                broken.append(f"要用到的 {len(lost)} 只没有行情 {lost[:5]}")
        if mode == "close" and not args.no_save and broken and st.get("settled") != day:
            print("::error::这次不结算，等下一次运行：", "；".join(broken))
        elif mode == "close" and not args.no_save and st.get("settled") != day:
            paper.ensure_books(st, cfg, day, float(idx_close.iloc[-1]))
            qi.loc[qi["dt"].dt.normalize() != today, "volume"] = 0       # 行情还是以前日期的：当天没有交易，不能按旧的开盘价成交
            paper.settle(st, day, qi, fac_now, cfg, ctx)
            paper.remember(st, day, lists, anchor_lists)
            tape.append(day, lists, anchor_lists, pd.concat([qi, etf]), pd.concat([fac_now, etf_fac]), {**names.to_dict(), **E_}, w["close"].index, float(idx_close.iloc[-1]), extra)
            paper.decide(st, day, lists, anchor_lists, qi, fac_now, cfg, ctx)
            paper.save(st)
        if mode == "close" and not args.no_save and st.get("settled") == day:     # 今天已经结算过，但新做法的名单当时没算出来：补进每日记录
            added = tape.fill(day, extra, pd.concat([qi, etf]), pd.concat([fac_now, etf_fac]), {**names.to_dict(), **E_})
            if added:
                print("每日记录补上：", "、".join(added))
        if st.get("books"):
            paper_out = paper.summary(st, qi, fac_now, cfg, ctx, day)
            paper_out["simple"] = {"last": sp["last_rebalance"], "next": simple.next_date(sp, cfg)}
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("纸上交易失败：", e)

    # ---- 规则冻结：和冻结时存的指纹比一比
    frozen = None
    try:
        frozen = freeze.check()
        if not frozen["ok"]:
            print("::warning::规则和冻结时不一样：", "；".join(frozen["changed"][:10]))
    except Exception as e:
        print("规则核对失败：", e)

    # ---- 仪表盘数据
    try:
        site_data.write(now=now, mode=mode, w=w, res=res, qi=qi, fac_now=fac_now, ind_map=ind_map, names=names,
                        mkt_series=strategy.market_state(idx_close, cfg["market"]["weekly_ma"]), mchg=mchg,
                        flows=flows, buy_codes=buy_codes, watch_codes=watch_codes, notes=notes, mlabel=mlabel,
                        cfg=cfg, fund=fund, extras=extras, finfo=finfo, turn_codes=turn_codes, fc_codes=fc_codes,
                        strat=strat, anchor=anchor_out, jingshui=js_out, duli=dl_out, paper=paper_out,
                        indices=indices, abc=abc_out, scores=scores, new=new_out, frozen=frozen)
    except Exception as e:
        print("仪表盘数据生成失败：", e)

    # ---- 写报告
    label ="收盘" if mode == "close" else "盘中"
    lines = [f"# A股选股报告 {now:%Y-%m-%d %H:%M}（{label}）", ""]
    if indices:
        lines.append("**大盘**：" + "；".join(
            f"{x['name']} {x['close']:.2f}（{(x['chg'] or 0) * 100:+.2f}%），{'在' if x['ok'] else '低于'} 20 周线 {x['ma_w']:.2f}"
            for x in indices))
    else:
        lines.append(f"**大盘**：沪深300 {mkt['close']:.2f}，{'在' if mkt['ok'] else '低于'} 20 周线 {mkt['ma_w']:.2f}")
    lines.append("")
    lines.append("> 只做参考：回测显示在 20 周线下方之后，市场平均反而涨得更多，不作为降仓依据（reports/market_filter.md）。")
    lines.append("")
    if mode == "intraday":
        lines.append("> 盘中数据：今天的K线还没走完，信号到收盘可能变化。")
        lines.append("")
    lines += ["## 持仓股", ""]
    if holdings:
        lines.append(md_table(hold_rows))
        lines += ["**提示**", ""] + (alerts or ["- 无"]) + [""]
    else:
        lines += ["还没有填写持仓，编辑 `holdings.yaml` 后自动出现。", ""]
    lines += ["## 测试区（原规则、A/B/C）", "",
              "> A、B、C 是 2026-12-23 换的新规则，只在大盘强势时出买入信号，先观察，不作为买入提示（reports/abc_mix.md、reports/backtest.md）；原规则是对照。", "",
              f"### 原规则：买入信号（{len(buy_rows)} 只）", "",
              "条件：周线向上 + 近5日RSI<30或底背离 + 今天MACD金叉 + 放量。按总分排序。", "",
              md_table(buy_rows),
              f"融资余额对比：{mlabel}", "",
              f"### 原规则：观察名单（等待金叉，前 {len(watch_rows)} 只）", "", md_table(watch_rows)]
    bt_sum = {}
    try:
        import json as _json
        bt_sum = {x["key"]: x["summary"] for x in _json.loads((REPORTS / "backtest.json").read_text(encoding="utf-8"))["strategies"]}
    except Exception as e:
        print("回测结果读取失败：", e)
    for k, (rows, wrows) in strat_rows.items():
        b = bt_sum.get(k)
        txt = (f"回测（2017 至今，5 只，涨 20% 或满 60 个交易日卖）：年化 {fmt(b['cagr'], 1, True)}，最大回撤 {fmt(b['mdd'], 0, True)}。" if b else "")
        if abc_out and k in abc_out and not abc_out[k]["market_ok"]:
            txt += "今天大盘弱势，不开仓；下面是大盘转强时会优先买的观察名单。"
        lines += [f"### 标准 {k} {cfg['strategies'][k]['name']}（测试）：信号 {len(rows)} 只，观察 {len(wrows)} 只", "",
                  txt + "名单只是规则筛出的候选，不是投资建议。", "", md_table(rows or wrows[:10])]
    if anchor_out:
        ar = [{"代码": h["code"], "名称": h["name"], "行业": h["industry"], "现价": fmt(h["price"]),
               "持有以来": fmt(h["ret"], 1, True) if h["ret"] is not None else "-", "排名": h["rank"] or "-",
               "提示": "下次调仓可能卖出" if h["warn"] else ""} for h in anchor_out["holdings"]]
        lines += [f"## 压舱石（低换手组合）：持有 {len(ar)} 只", "",
                  f"上次调仓 {anchor_out['last_rebalance']}，下次调仓 {anchor_out['next_rebalance']} 收盘。"
                  f"本次买入：{'、'.join(b['name'] for b in anchor_out['buys']) or '无'}；"
                  f"卖出：{'、'.join(x['name'] for x in anchor_out['sells']) or '无'}。", "", md_table(ar)]
        sm = anchor_out.get("small")
        if sm:
            sr = [{"代码": h["code"], "名称": h["name"], "行业": h["industry"], "现价": fmt(h["price"]),
                   "持有以来": fmt(h["ret"], 1, True) if h["ret"] is not None else "-", "排名": h["rank"] or "-"}
                  for h in sm["holdings"]]
            lines += [f"### {sm['name']}：持有 {len(sr)} 只（跌出前 {sm['keep_rank']} 名才换）", "", md_table(sr)]
    if js_out:
        jr = [{"代码": c, "名称": names.get(c, ""), "行业": ind_map.get(c, "-"),
               "现价": fmt(qi.at[c, "price"]) if c in qi.index else "-",
               "池内排名": next((x["rank"] for x in js_out["pool"] if x["code"] == c), "-")} for c in js_buy]
        lines += [f"## 静水回踩：买入信号 {len(jr)} 只，观察 {len(js_watch)} 只", "",
                  f"因子池（低波动 + 低换手 + 低 PB 前 {js_out['pool_pct']:.0%}）{js_out['pool_size']} 只里的回踩信号。"
                  "第二天开盘买，收盘涨到 +25% 或满 12 周卖出。", "", md_table(jr)]
    if dl_out:
        dr = [{"顺序": x["order"], "代码": x["code"], "名称": names.get(x["code"], ""), "行业": ind_map.get(x["code"], "-"),
               "现价": fmt(qi.at[x["code"], "price"]) if x["code"] in qi.index else "-",
               "单季扣非(亿)": fmt(x["dedt"]), "同比增量(亿)": fmt(x["yoy"]), "20日涨幅": fmt(x["d20"], 1, True),
               "60日涨幅": fmt(x["d60"], 1, True)} for x in sorted(dl_out["cand"], key=lambda x: x["order"])]
        head = (f"**出信号：明天开盘买前 {dl_out['buy_n']} 只**（正在持有上一轮时不加仓），持有 {dl_out['hold_days']} 个交易日。"
                if dl_out["signal"] else f"没有信号，不买。下面是预备名单，跌停达到 {dl_out['need']} 家、或 5 日累计跌 5% 才买前 {dl_out['buy_n']} 只。")
        lines += [f"## 独立思考：今天跌停 {dl_out['ndt']} 家 / 需要 {dl_out['need']} 家；5 日累计 {dl_out['m5'] * 100:+.1f}% / 需要 ≤ -5%", "", head, "", md_table(dr)]
    if paper_out:
        pr = [{"账户": b["name"], "开始": b["start"], "总收益": fmt(b["ret"], 2, True),
               "同期沪深300": fmt(b["idx_ret"], 2, True), "已实现盈亏": fmt(b["realized"], 0),
               "浮动盈亏": fmt(b["unrealized"], 0), "持仓": len(b["positions"]), "已平仓": b["n_closed"],
               "胜率": fmt(b["win_rate"], 0, True), "_g": b["group"]} for b in paper_out["books"]]
        for g, t in (("big", "## 纸上交易（每个账户 100 万）"), ("small", "## 纸上交易（每个账户 2 万）")):
            lines += [t, "", md_table([{k: v for k, v in r.items() if k != "_g"} for r in pr if r["_g"] == g])]
    turn_rows = []
    for c in dict.fromkeys(turn_codes + fc_codes):
        fi = finfo.loc[c] if c in finfo.index else {}
        src = "+".join(x for x, ok in [("财报", c in turn_codes), ("预告", c in fc_codes)] if ok)
        turn_rows.append({"代码": c, "名称": names.get(c, ""), "现价": fmt(qi.at[c, "price"]) if c in qi.index else "-",
                          "来源": src, "最新季度": str(pd.Timestamp(fi["period"]).date()) if len(fi) else "-",
                          "单季扣非(亿)": fmt(fi["dedt_q"] / 1e8) if len(fi) else "-",
                          "此前连亏季数": fmt(fi["prior_losses"], 0) if len(fi) else "-",
                          "营收同比": fmt(fi["rev_yoy"], 1, True) if len(fi) else "-",
                          "周线趋势": "向上" if at("trend", c) else "否", "行业": ind_map.get(c, "-")})
    lines += [f"## 扭亏名单（{len(turn_rows)} 只）", "",
              "财报：最新单季扣非转正，此前连续≥2季亏损，同比改善且营收同比增长（报告期截止日后90天内）。"
              "预告：近90天业绩预告净利润下限转正且去年同期亏损。只列名单，不代表买入信号。", "",
              md_table(turn_rows)]
    lines += ["## 说明", "",
              f"- 全市场 {len(codes)} 只，今天有成交 {len(bars)} 只，今天除权 {n_ex} 只。",
              f"- 止损价 = 现价（持仓用最高收盘）- {mult:g}×ATR；持仓另与 成本-{mult:g}×ATR 取较高者。",
              "- 资金流来自东方财富按单笔大小的估算，仅作参考。"] + [f"- {n}" for n in notes]
    text = "\n".join(lines) + "\n"

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "latest.md").write_text(text, encoding="utf-8")
    hdir = REPORTS / "history" / f"{today:%Y-%m-%d}"
    hdir.mkdir(parents=True, exist_ok=True)
    (hdir / f"{now:%H%M}.md").write_text(text, encoding="utf-8")
    print(text)

    # ---- 收盘：保存数据
    if mode == "close" and not args.no_save:
        store.save_day(bars, today)
        fac_all = factors.set_index("code")
        upd = new_fac.set_index("code")
        fac_all = pd.concat([fac_all[~fac_all.index.isin(upd.index)], upd]).reset_index()
        store.write_meta("factors", fac_all)
        live_ = bars["code"].unique()
        try:
            k_ = store.update_hist(today, upd["factor"].reindex(live_), qi["float_shares"].reindex(live_))
            print(f"历史股本表新增 {k_} 个台阶")
        except Exception as e:
            print("历史股本表更新失败：", e)
        if not iq.empty:
            row = {"date": today, "open": float(qi.at[index_code, "open"]),
                   "close": float(qi.at[index_code, "price"]), "high": float(qi.at[index_code, "high"]),
                   "low": float(qi.at[index_code, "low"]), "volume": float(qi.at[index_code, "volume"])}
            ih = idx_hist[pd.to_datetime(idx_hist["date"]) < today]
            store.write_meta("index", pd.concat([ih, pd.DataFrame([row])], ignore_index=True))
        try:
            new_uni = sources.universe()
            if len(new_uni) > 0.9 * len(uni):
                store.write_meta("universe", sources.merge_universe(uni, new_uni, live_))
                missing = sorted(set(new_uni["code"]) - set(fac_all["code"]))
                if missing:
                    print("补下载新股：", missing)
                    with tempfile.TemporaryDirectory() as tmp:
                        subprocess.run([sys.executable, str(ROOT / "scripts" / "backfill.py"), "--cache", tmp,
                                        "--codes", *missing], check=False)
        except Exception as e:
            print("股票列表更新失败：", e)
        upd_day = pd.to_datetime(industry["updated"]).max() if "updated" in industry else None
        if upd_day is None or (today - upd_day).days >= 7:
            try:
                ind_new = sources.sw1_industries()
                if len(ind_new) > 1000:
                    ind_new["updated"] = today
                    ind_new = pd.concat([ind_new, industry[~industry["code"].isin(set(ind_new["code"]))]], ignore_index=True)      # 某个行业没取到时，沿用上次的分类
                    store.write_meta("industry", ind_new)
            except Exception as e:
                print("行业更新失败：", e)
        if today.month == 1:
            store.compact_year(today.year - 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
