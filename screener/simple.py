"""简单做法：不挑买点，只买"波动小、换手低、市净率低"的股票，多拿几只，和三策略组合并排比较（2026-12-23 加）。

股票池和三项排名直接用静水回踩的因子池（screener/jingshui.py 的 pool），再去掉连亏 2 季、近 4 季合计亏损的。
每 4 周的周五收盘排一次名，记下前 60 名；第二天开盘：
  持有的跌出前"只数 × 3"名就卖；空出来的位置按排名从前往后补，买不进、买不起就看下一只，只在前"只数 × 3"名里找。
只数按金额定（config 的 simple.by_cap），每只约 4000 元以上：钱太少拿太多只，每笔最低 5 元的佣金会吃掉收益。
两次排名之间名单不变。规则没有挑过参数，依据见 reports/books_review.md。

状态文件：data/portfolio/simple.json
"""
from __future__ import annotations

import json

import pandas as pd

from . import anchor, fundpanel, store

STATE = store.DATA / "portfolio" / "simple.json"


def slots(cap: float, cfg: dict) -> int:
    """这个金额拿几只。"""
    return [int(n) for c, n in cfg["simple"]["by_cap"] if cap >= c][-1]


def ranks(pl: pd.DataFrame, fund: dict, cfg: dict) -> list[str]:
    """pl：jingshui.pool 的结果（已按排名排好）。返回前 list 名的代码。"""
    S = cfg["simple"]
    codes = list(pl.index)
    bad = fundpanel.lossy_now(pd.Index(codes), fund, S["loss_quarters"])
    return [c for c in codes if not bool(bad.get(c, True))][: S["list"]]


def load() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"last_rebalance": None, "list": []}


def update(state: dict, today: pd.Timestamp, pl: pd.DataFrame, fund: dict, cfg: dict) -> dict:
    """到了调仓日就重新排名并存下来；没到就原样返回。"""
    if not anchor.should_rebalance(state, today, {"anchor": cfg["simple"]}):
        return state
    new = ranks(pl, fund, cfg)
    if len(new) < cfg["simple"]["list"] // 2:                # 数据明显不全就不换，下次再试
        print(f"简单做法：只排出 {len(new)} 只，数据不全，这次不调仓")
        return state
    state = {"last_rebalance": today.strftime("%Y-%m-%d"), "list": new}
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    return state


def next_date(state: dict, cfg: dict) -> str | None:
    """下次调仓是哪天（周五休市时会顺延）。"""
    if not state.get("last_rebalance"):
        return None
    S = cfg["simple"]
    d = pd.Timestamp(state["last_rebalance"]) + pd.Timedelta(days=7 * S["every_weeks"] - 4)
    while d.weekday() != S["rebalance_weekday"]:
        d += pd.Timedelta(days=1)
    return d.strftime("%Y-%m-%d")
