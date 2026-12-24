"""补漏掉的日线（某天收盘没跑成，或某几只股票那天没取到行情）。

不能直接用同花顺 / 腾讯给的后复权价：它们对分红用加法，和仓库里的标准乘法复权不是同一个数（茅台差 4 倍多），
接在一起会凭空跳一大截（2026-12-24 查出，以前的 backfill 就是这么补的，好在从没触发过）。
腾讯日线一批量取就被拦，同花顺并发高了也报错，所以主要靠两样能批量拿、又准的东西：
  除权参考价 = 新浪的"当时价格 ÷（1 + 官方涨跌幅）"。新浪的价格是收盘前几分钟的快照，不能当收盘价；
               但价格和涨跌幅是同一时刻的，相除就是准确的参考价（那天没除权 = 前收盘）
  收盘价     = 下一个交易日的参考价（今天的用实时行情里的"昨收"）。和快照差 0.3% 以上（可能是下一天除权）的必须问同花顺，问不到就算补不上。
               剩下的误差：下一天的分红不到 0.3% 时会漏掉这笔分红，复权因子最多差 0.3%
真实涨跌 = 收盘价 ÷ 除权参考价 - 1；后复权收盘 = 上一根已存的 ×（1 + 涨跌）；因子 = 后复权收盘 ÷ 真实收盘。
开高低：问过同花顺的用真实的，其余用收盘价代替（只影响那一天的买点判断，不影响涨跌、净值和复权因子）。
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import sources, store

SINA = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_qsfx_zjlrqs?page=1&num={n}&sort=opendate&asc=0&daima={c}"
NEAR = 0.003             # 快照和下一天参考价差得比这多：可能是尾盘波动，也可能是下一天除权，两者分不清，必须问同花顺
WAIT = 0.6
_ths = threading.Semaphore(2)


def snapshot(code: str, n: int) -> pd.DataFrame:
    """新浪最近 n 个交易日：px（收盘前的快照价）、ref（除权参考价，到分）、vol（手，约数）。停牌的日子没有。从早到晚。"""
    r = sources._get(SINA.format(n=n, c=code), headers={"Referer": "https://vip.stock.finance.sina.com.cn/"}, retries=4)
    x = {}
    for d in json.loads(r.text or "[]") or []:
        px, na, ra = float(d["trade"] or 0), float(d["netamount"] or 0), float(d["ratioamount"] or 0)
        if px > 0 and float(d["turnover"] or 0) > 0 and d["changeratio"] not in (None, ""):
            x[pd.Timestamp(d["opendate"])] = (px, round(px / (1 + float(d["changeratio"])), 2), na / ra / px / 100 if abs(ra) > 2e-4 else np.nan)
    k = pd.DataFrame.from_dict(x, orient="index", columns=["px", "ref", "vol"])
    return k.set_axis(pd.DatetimeIndex(k.index)).sort_index()        # 一行都没有时索引也得是日期，不然后面比较会报错


def exact(code: str) -> pd.DataFrame | None:
    """同花顺不复权日线（慢，只给少数股票用）。取不到返回 None。"""
    for k in range(5):
        try:
            with _ths:
                return sources.ths_recent(f"hs_{code[2:]}").set_index("date")
        except Exception:
            time.sleep(WAIT * (k + 1))          # 它常报 502，隔一会儿就好
    return None


def one(code: str, days: set, prev: pd.Series, today: pd.Timestamp, yclose: float, full: bool = False) -> tuple[pd.DataFrame, dict] | None:
    """prev：最近一次的 factor、raw_close、last_date；yclose：今天行情里的昨收；full：开高低也要真实的。
    返回（补的日线，新的因子行）；那几天停牌的返回 None。"""
    s = snapshot(code, int(np.busday_count(prev["last_date"].date(), today.date())) + 6)
    s = s[(s.index > prev["last_date"]) & (s.index < today)]
    if s.empty:
        return None
    if not set(s.index) <= days:
        raise ValueError(f"缺的不止这几天：{[f'{d:%m-%d}' for d in s.index]}")
    nxt = [*s["ref"].iloc[1:], yclose]                               # 每天的下一个参考价
    odd = [not (y > 0) or abs(y / p - 1) > NEAR for y, p in zip(nxt, s["px"])]
    raw = exact(code) if full or any(odd) else None
    P, last, rows = prev["factor"] * prev["raw_close"], prev["raw_close"], []
    for (d, x), y, o in zip(s.iterrows(), nxt, odd):
        k = raw.loc[d] if raw is not None and d in raw.index and raw.at[d, "volume"] > 0 else None
        if k is None and o:              # 不能拿参考价顶替：下一天有分红的话，会把这笔分红永久丢掉
            raise ValueError(f"{d:%Y-%m-%d} 收盘价定不下来（快照 {x['px']}，下一天参考价 {y}）")
        c = float(k["close"]) if k is not None else float(y)
        base = last if abs(x["ref"] - last) < 0.0051 else x["ref"]   # 差不到一分钱是四舍五入，不是除权
        P *= c / base
        f, v = P / c, float(k["volume"]) if k is not None else x["vol"]
        if not (v > 0):
            raise ValueError(f"{d:%Y-%m-%d} 没有成交量")
        rows.append({"date": d, "code": code, **{q: (float(k[q]) if k is not None else c) * f for q in ("open", "high", "low")}, "close": P, "volume": v, "real": k is not None})
        last = c
    return pd.DataFrame(rows), {"code": code, "factor": P / last, "raw_close": last, "last_date": s.index[-1]}


def fill(days, today: pd.Timestamp, yclose: pd.Series, codes: list[str] | None = None, full=(), workers: int = 6) -> tuple[pd.DataFrame, list[str]]:
    """补 days 这几天的日线并更新复权因子。yclose：code → 今天行情里的昨收。codes=None：全部股票（约 15 分钟）。full：开高低也要真实值的股票。
    返回（更新后的因子表，补不上的代码）。超过 2% 的股票补不上就报错，不写任何东西。"""
    fac = store.read_meta("factors")
    fac["last_date"] = pd.to_datetime(fac["last_date"])
    F, days, full = fac.set_index("code"), {pd.Timestamp(d) for d in days}, set(full)
    todo = [c for c in (codes if codes is not None else F.index) if c in F.index and F.at[c, "last_date"] < max(days)]

    def run(c):
        try:
            return c, one(c, days, F.loc[c], today, float(yclose.get(c, np.nan)), c in full), None
        except Exception as e:
            return c, None, e
    got, upd, left, err = [], [], todo, {}
    for n in (workers, 2):                       # 第一轮没成的，慢一点再来一轮
        err = {}
        with ThreadPoolExecutor(n) as ex:
            for c, r, e in ex.map(run, left):
                if e is not None:
                    err[c] = str(e)[:70]
                elif r is not None:
                    got.append(r[0])
                    upd.append(r[1])
        left = list(err)
        if len(left) > 0.3 * len(todo) + 3:      # 大面积失败是网站连不上，不用再试
            break
    bad, why = left, [f"{c}（{m}）" for c, m in err.items()]
    b = pd.concat(got, ignore_index=True) if got else pd.DataFrame(columns=[*store.COLS, "real"])
    print(f"补日线：查了 {len(todo)} 只，补上 {len(upd)} 只（{int(b['real'].sum())} 条有真实开高低），停牌 {len(todo) - len(upd) - len(bad)} 只，补不上 {len(bad)} 只", why[:5], flush=True)
    if len(bad) > max(3, 0.02 * len(todo)):
        raise RuntimeError(f"补不上的太多（{len(bad)} / {len(todo)}），这次不写，下次再试")
    if got:
        for d, g in b.groupby("date"):
            store.save_day(g[store.COLS], pd.Timestamp(d))
        u = pd.DataFrame(upd)
        fac = pd.concat([fac[~fac["code"].isin(u["code"])], u], ignore_index=True)
        store.write_meta("factors", fac)
    return fac, bad
