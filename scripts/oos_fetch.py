"""下载"规则没见过的数据"：2010–2016 年的老行情，和 2017 年以来退市的股票（研究用，可中断后继续；放缓存目录，不进仓库）。

    python scripts/oos_fetch.py dead_list          # 找出退市股：逐个代码问行情，不在现有股票池里的就是
    python scripts/oos_fetch.py raw|hfq            # 同花顺：不复权 / 后复权日线（在市股票，2010-01 ~ 2016-12）
    python scripts/oos_fetch.py real               # 新浪：每天真实收盘价、换手率、成交额（2010-03 起，含退市股全程）
    python scripts/oos_fetch.py fin                # 同花顺：全部历史单季财报 + 净资产（含退市股）
    python scripts/oos_fetch.py dead_k|dead_bonus  # 腾讯：退市股不复权 / 后复权日线；同花顺：退市股分红记录
缓存目录：环境变量 COMBO_CACHE 下的 oos/。
"""
from __future__ import annotations

import os
import random
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from screener import fundamentals, sources, store  # noqa: E402
import fetch_flows  # noqa: E402

CACHE = Path(os.environ.get("COMBO_CACHE", tempfile.gettempdir()))
DIR = CACHE / "oos"
START, END = "2010-01-01", "2016-12-31"


def old_codes() -> list[str]:
    """2016 年底前上市、现在还在的（正式数据 2016 年里有的）。"""
    return sorted(x for x in pd.read_parquet(ROOT / "data" / "daily" / "2016.parquet", columns=["code"])["code"].unique() if x[:2] in ("sh", "sz"))


def dead_codes() -> list[str]:
    return pd.read_parquet(DIR / "dead_list.parquet")["code"].tolist()


def dead_list():
    have = set(store.read_meta("universe")["code"])
    c = [f"sh{i}" for i in range(600000, 604000)] + [f"sh{i}" for i in range(605000, 605600)] + [f"sh{i}" for i in range(688001, 688990)]
    c += [f"sz{i:06d}" for i in range(1, 3100)] + [f"sz{i}" for i in range(300001, 301700)]
    c = [x for x in c if x not in have]
    out = []

    def one(ch):
        r = sources._get("https://qt.gtimg.cn/q=" + ",".join(ch))
        o = []
        for line in r.content.decode("gbk", errors="ignore").split(";"):
            if '="' in line:
                k, b = line.split('="', 1)
                f = b.strip().rstrip('"').split("~")
                if len(f) > 40:
                    o.append((k.strip().split("v_")[-1], f[1], f[3], f[30], f[40]))
        return o
    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(one, [c[i:i + 60] for i in range(0, len(c), 60)]):
            out += r
    d = pd.DataFrame(out, columns=["code", "name", "price", "ts", "flag"])
    d.to_parquet(DIR / "dead_list.parquet", index=False)
    print(len(c), "个代码，查到", len(d)); print(d.flag.value_counts().to_dict()); print(d.head(20).to_string())


def pull(name, codes, fn, workers, pause=0.1):
    d = DIR / name
    d.mkdir(parents=True, exist_ok=True)
    todo = [c for c in codes if not (d / f"{c}.parquet").exists()]
    t0, n, bad, row, lock = time.time(), 0, 0, 0, threading.Lock()
    print(f"{name}：共 {len(codes)}，待下载 {len(todo)}", flush=True)

    def one(c):
        nonlocal n, bad, row
        if row >= 25:            # 连续失败：多半被限流，停下来不硬撞
            return
        try:
            x = fn(c)
            x.to_parquet(d / f"{c}.tmp", index=False)
            (d / f"{c}.tmp").rename(d / f"{c}.parquet")
            with lock:
                n, row = n + 1, 0
        except Exception as e:
            with lock:
                bad, row = bad + 1, row + 1
                if bad <= 8:
                    print("失败", c, type(e).__name__, str(e)[:90], flush=True)
        if (n + bad) % 300 == 0:
            print(f"{name} {n + bad}/{len(todo)} 失败 {bad} 用时 {time.time() - t0:.0f}s", flush=True)
        time.sleep(pause + random.random() * pause)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    print(f"{name} 完成 {n}，失败 {bad}，{time.time() - t0:.0f}s", flush=True)


def f_ths(fq):
    def f(c):
        x = sources.ths_kline(f"hs_{c[2:]}", fq, START)
        return x[x.date <= END] if len(x) else pd.DataFrame(columns=["date", "open", "close", "high", "low", "volume"])
    return f


def f_real(c):
    j = fetch_flows.get("https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_qsfx_zjlrqs?page=1&num=4200&sort=opendate&asc=0"
                        f"&daima={c}", "https://vip.stock.finance.sina.com.cn/", pause=0.25).json()
    o = []
    for x in j or []:
        ra, na, px = float(x["ratioamount"] or 0), float(x["netamount"] or 0), float(x["trade"] or 0)
        if px > 0:
            o.append((x["opendate"], px, float(x["changeratio"] or 0), float(x["turnover"] or 0), na / ra if abs(ra) > 2e-4 else None))
    return pd.DataFrame(o, columns=["date", "px", "chg", "turn", "amt"])       # chg：官方涨跌幅，已按除权（含配股）处理


def f_fin(c):
    a = fundamentals.ths_income(c)
    b = fundamentals._rows(fundamentals._flash(c[2:], "debt"), "report", {"goodwill": "商誉", "equity": "归属于母公司所有者权益合计", "cap": "实收资本（或股本）"})
    return a.merge(b, on="period", how="outer").sort_values("period")


def f_dead_k(c):
    """腾讯限流很严：只要不复权的，而且只问新浪数据里有成交的那几年，慢慢来。"""
    r = DIR / "real" / f"{c}.parquet"
    if not r.exists():
        raise RuntimeError("先跑 real")
    d = pd.read_parquet(r, columns=["date"])["date"]
    if d.empty:
        return pd.DataFrame(columns=["date", "open", "close", "high", "low", "volume"])
    out, y, y1 = [], int(d.min()[:4]), int(d.max()[:4])
    while y <= y1:
        out.append(sources._kline(c, f"{y}-01-01", f"{y + 1}-12-31", 640, ""))
        y += 2
        time.sleep(0.6)
    return pd.concat(out)


def f_dead_bonus(c):
    import fix_adjust
    t = DIR / "_b"
    (t / "bonus").mkdir(parents=True, exist_ok=True)
    fix_adjust.fetch_bonus(c, t)
    return pd.read_parquet(t / "bonus" / f"{c}.parquet")


if __name__ == "__main__":
    DIR.mkdir(parents=True, exist_ok=True)
    k = sys.argv[1]
    if k == "dead_list":
        dead_list()
    elif k == "raw":
        pull(k, old_codes(), f_ths("00"), 6)
    elif k == "hfq":             # 只给有异常涨跌（多为配股）的股票下载，名单由 oos_build.py 生成
        pull(k, (DIR / "need_hfq.txt").read_text().split(), f_ths("02"), 6)
    elif k == "real":
        pull("real", dead_codes() + old_codes(), f_real, 4)
    elif k == "fin":
        pull("fin", old_codes() + dead_codes(), f_fin, 5)
    elif k == "dead_k":
        pull("dead_k", dead_codes(), f_dead_k, 2)
    elif k == "dead_bonus":
        pull("dead_bonus", dead_codes(), f_dead_bonus, 3)
