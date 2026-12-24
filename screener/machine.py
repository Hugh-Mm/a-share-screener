"""机器选股：每 4 周给股票池里的每只股票打一次分，记下前 60 名（2026-12-24 加，只进纸上账户和测试区，不进"今天"页）。

40 个量价和财报指标，各自换成股票池里的百分位排名；岭回归和梯度提升树各打一个分，两个分的排名相加。
模型是训练好的文件（data/models/，训练程序 scripts/ideas.py model），这里只负责读和算，不需要安装 lightgbm。
股票池和静水回踩的因子池一样（screener/jingshui.py 的 pool）。财报按法定披露截止日才能用，和训练时一样。
防火门关着的时候（screener/valuation.py：又贵又跌破均线）名单记成 [CASH]，意思是清仓、先不买。
测试结果见 reports/ideas_20261224.md。

状态文件：data/portfolio/machine.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import anchor, fundpanel, store
from . import indicators as ind
from .fundamentals import avail_date

STATE = store.DATA / "portfolio" / "machine.json"
MODELS = store.DATA / "models"
CASH = "清仓"
TAIL = 262                    # 最长的指标要用 250 天前的价格


# ------------------------------------------------------------------ 指标。X 里是宽表：o h l c 开高低收，F 停牌时沿用的收盘，pc 前收，r 涨跌幅，turn 换手，amt 成交额 …

def roll(x, k, f, q=.6):
    r = x.rolling(k, min_periods=max(3, int(k * q)))
    return getattr(r, f)()


def _pv(X, k):
    """每天的涨跌和换手（取对数）的相关系数。"""
    a, b = X["r"], np.log(X["turn"].where(X["turn"] > 0))
    b = b.where(a.notna())
    a = a.where(b.notna())
    m = lambda x: roll(x, k, "mean")  # noqa: E731
    ma, mb = m(a), m(b)
    return (m(a * b) - ma * mb) / np.sqrt((m(a * a) - ma ** 2) * (m(b * b) - mb ** 2))


def _count(X, hit, k):
    return roll(hit.astype("float32").where(X["r"].notna()), k, "sum")


FEAT = {
    **{f"涨幅{k}": (lambda X, k=k: X["F"] / X["F"].shift(k) - 1) for k in (5, 20, 60, 120, 250)},
    **{f"波动{k}": (lambda X, k=k: roll(X["r"], k, "std")) for k in (20, 60, 120)},
    "最大单日涨20": lambda X: roll(X["r"], 20, "max"), "最大单日跌20": lambda X: roll(X["r"], 20, "min"), "偏度60": lambda X: roll(X["r"], 60, "skew"),
    **{f"换手{k}": (lambda X, k=k: roll(X["turn"], k, "mean")) for k in (5, 20, 60, 120)},
    "换手5比60": lambda X: roll(X["turn"], 5, "mean") / roll(X["turn"], 60, "mean"), "换手20比120": lambda X: roll(X["turn"], 20, "mean") / roll(X["turn"], 120, "mean"),
    "振幅20": lambda X: roll(X["h"] / X["l"] - 1, 20, "mean"),
    **{f"离均线{k}": (lambda X, k=k: X["F"] / roll(X["F"], k, "mean") - 1) for k in (20, 60, 250)},
    "离年高点": lambda X: X["F"] / roll(X["F"], 250, "max") - 1, "离年低点": lambda X: X["F"] / roll(X["F"], 250, "min") - 1,
    "隔夜20": lambda X: roll(X["o"] / X["pc"] - 1, 20, "sum"), "日内20": lambda X: roll(X["c"] / X["o"] - 1, 20, "sum"),
    "量价相关20": lambda X: _pv(X, 20), "冲击成本20": lambda X: roll(X["r"].abs() / X["amt"].where(X["amt"] > 0), 20, "mean"),
    "涨停次数20": lambda X: _count(X, X["r"] > .095, 20), "跌停次数20": lambda X: _count(X, X["r"] < -.095, 20),
    "波动收缩": lambda X: roll(X["r"], 20, "std") / roll(X["r"], 120, "std"),
    "流通市值": lambda X: X["fmv"], "总市值": lambda X: X["tmv"], "股价": lambda X: X["raw"],
    "净资产比市值": lambda X: X["bp"], "盈利比市值": lambda X: X["ep"], "营收比市值": lambda X: X["rev"] / X["tmv0"], "净资产回报": lambda X: X["ep"] / X["bp"].where(X["bp"] > 0),
    "扣非改善": lambda X: X["yoy"] / X["tmv0"], "扣非改善加速": lambda X: X["yoy2"] / X["tmv0"], "营收增速": lambda X: X["revg"],
}                                                                                # 不放行业：后来退市的股票都没有行业分类，训练时会从这里认出它们


def fin_columns(fin: pd.DataFrame) -> pd.DataFrame:
    """财报算出训练要用的几列（按季度）。"""
    fin = fin.sort_values(["code", "period"]).copy()
    fin["avail"] = fin["period"].map(avail_date)
    g = fin.groupby("code")
    fin["ttm_np"], fin["ttm_rev"] = g["np_q"].rolling(4).sum().values, g["rev_q"].rolling(4).sum().values
    fin["yoy"] = fin["dedt_q"] - g["dedt_q"].shift(4)
    fin["yoy2"] = fin["yoy"] - fin.groupby("code")["yoy"].shift(1)
    r4 = g["rev_q"].shift(4)
    fin["revg"] = (fin["rev_q"] / r4 - 1).where(r4 > 0)
    return fin


def features(w: dict, qfq: pd.DataFrame, fund: dict, pool, shares: pd.DataFrame | None = None) -> pd.DataFrame:
    """最后一天，股票池里每只股票的 40 个指标（百分位排名 − 0.5，没有数据记 0）。pool：股票池的代码。"""
    codes, day = w["close"].columns, w["close"].index[-1]
    if shares is None:
        shares = store.read_meta("shares").set_index("code")
    t = lambda x: x.iloc[-TAIL:].astype("float32")  # noqa: E731
    c, q = w["close"], qfq.ffill()
    X = {"o": t(w["open"]), "h": t(w["high"]), "l": t(w["low"]), "c": t(c), "F": t(c.ffill()), "pc": t(ind.prev_valid(c)), "fmv": t(fund["float_mv"])}
    X["r"] = t(c / ind.prev_valid(c) - 1)
    X["amt"] = t(w["volume"] * 100 * q)
    X["turn"] = X["amt"] / X["fmv"]
    X["tmv0"] = t(q * shares["total_shares"].reindex(codes).values)
    X["tmv"], X["raw"] = X["tmv0"], t(q)                                             # 只看最后一天：前复权价就是真实股价，股本就是现在的
    fin = fin_columns(fundpanel._read("fin_q"))
    one = pd.DatetimeIndex([day])
    for k, col in (("eq", "equity"), ("np", "ttm_np"), ("rev", "ttm_rev"), ("yoy", "yoy"), ("yoy2", "yoy2"), ("revg", "revg")):
        v = fundpanel._asof_wide(fin.dropna(subset=[col]), col, one, codes)
        X[k] = pd.DataFrame(np.broadcast_to(v.values, X["c"].shape), index=X["c"].index, columns=codes)
    X["bp"], X["ep"] = X["eq"] / X["tmv0"], X["np"] / X["tmv0"]
    pool = [x for x in pool if x in codes]
    out = pd.DataFrame({k: f(X).iloc[-1].reindex(pool).astype("float32") for k, f in FEAT.items()})
    return (out.where(np.isfinite(out)).rank(pct=True) - .5).fillna(0.0).astype("float16")


# ------------------------------------------------------------------ 模型

class Trees:
    """读 lightgbm 存的文本模型并预测（只支持数值型、没有缺失值，正好是我们的用法）。"""

    def __init__(self, text: str):
        self.trees = []
        for block in text.split("\nTree=")[1:]:
            kv = dict(x.split("=", 1) for x in block.split("\n") if "=" in x)
            g = lambda k, t: np.array(kv[k].split(), dtype=t)  # noqa: B023,E731
            if int(kv.get("num_cat", 0)):
                raise ValueError("模型里有类别型指标，这里不支持")
            self.trees.append((g("split_feature", int), g("threshold", float), g("left_child", int), g("right_child", int), g("leaf_value", float)) if int(kv["num_leaves"]) > 1 else (None, None, None, None, g("leaf_value", float)))

    def predict(self, x: np.ndarray) -> np.ndarray:
        x, out, rows = np.asarray(x, dtype=float), np.zeros(len(x)), np.arange(len(x))
        for f, thr, lc, rc, leaf in self.trees:
            if f is None:
                out += leaf[0]
                continue
            node = np.zeros(len(x), int)
            while (node >= 0).any():
                go = node >= 0
                n = node[go]
                node[go] = np.where(x[rows[go], f[n]] <= thr[n], lc[n], rc[n])
            out += leaf[~node]
        return out


def score(feat: pd.DataFrame, name: str) -> pd.Series:
    """两个模型的百分位排名相加，越高越好。"""
    J = json.loads((MODELS / f"{name}.json").read_text(encoding="utf-8"))
    x = feat[J["features"]].astype("float32").values
    a = pd.Series(x @ np.array(J["ridge"], dtype=np.float32), index=feat.index)
    b = pd.Series(Trees((MODELS / f"{name}.txt").read_text(encoding="utf-8")).predict(x), index=feat.index)
    return (a.rank(pct=True) + b.rank(pct=True)).sort_values(ascending=False, kind="stable")


# ------------------------------------------------------------------ 每 4 周更新一次

def load() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"last_rebalance": None, "list": [], "shut": False}


def update(state: dict, today: pd.Timestamp, pool, w: dict, qfq: pd.DataFrame, fund: dict, cfg: dict, shut: bool) -> dict:
    """到了调仓日就重新打分并存下来；没到就原样返回。"""
    M = cfg["machine"]
    if not anchor.should_rebalance(state, today, {"anchor": M}):
        return state
    if len(pool) < 1000:                                      # 数据明显不全就不换，下次再试
        print(f"机器选股：股票池只有 {len(pool)} 只，数据不全，这次不调仓")
        return state
    s = score(features(w, qfq, fund, pool), M["model"])
    state = {"last_rebalance": today.strftime("%Y-%m-%d"), "list": list(s.index[: M["list"]]), "shut": bool(shut), "model": M["model"], "pool": len(pool)}
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    return state


def signal(state: dict) -> list[str]:
    return [CASH] if state.get("shut") else state["list"]


def next_date(state: dict, cfg: dict) -> str | None:
    from . import simple
    return simple.next_date(state, {"simple": cfg["machine"]})
