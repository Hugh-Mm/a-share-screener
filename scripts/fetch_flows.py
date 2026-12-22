"""下载场外资金数据的历史（研究用，可中断后继续；原始文件放缓存目录，不进仓库）。

    python scripts/fetch_flows.py etf      # 上交所每只 ETF 每天的份额（2016 起，万份）
    python scripts/fetch_flows.py margin   # 上交所两融汇总（每天）+ 个股融资余额（每 5 个交易日）
    python scripts/fetch_flows.py stock    # 新浪：每只股票每天的资金净流入、主力（大单）净流入
    python scripts/fetch_flows.py price    # 主要 ETF 的日线价格（同花顺）
    python scripts/fetch_flows.py real     # 新浪：每只股票每天的真实（不复权）收盘价、真实换手率、成交额，用来修正历史股本
缓存目录：环境变量 COMBO_CACHE 下的 flows/。
没有的：深交所 ETF 份额（接口连不上）、北向资金历史、开放式基金申购赎回。
"""
from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from screener import sources, store  # noqa: E402

DIR = Path(os.environ.get("COMBO_CACHE", tempfile.gettempdir())) / "flows"
SSE = "https://query.sse.com.cn/"
loc = threading.local()
stop = threading.Event()
fails = [0]


def get(url, ref, tries=4, pause=0.15):
    if not hasattr(loc, "s"):
        loc.s = requests.Session()
        loc.s.headers["User-Agent"] = "Mozilla/5.0"
    for i in range(tries):
        if stop.is_set():
            raise RuntimeError("已停止")
        try:
            r = loc.s.get(url, headers={"Referer": ref}, timeout=30)
            if r.status_code == 200 and not r.text.lstrip().startswith("<"):
                fails[0] = 0
                time.sleep(pause + random.random() * pause)
                return r
            err = r.status_code
        except requests.RequestException as e:
            err = type(e).__name__
        time.sleep(3 * (i + 1))
    fails[0] += 1
    if fails[0] >= 12:           # 连续失败说明被限流，停下来，不硬撞
        stop.set()
    raise RuntimeError(f"{err}")


def run(name, items, fn, workers):
    d = DIR / name
    d.mkdir(parents=True, exist_ok=True)
    todo = [x for x in items if not (d / f"{x}.json").exists()]
    t0, done = time.time(), [0, 0]
    print(f"{name}：共 {len(items)}，待下载 {len(todo)}", flush=True)

    def one(x):
        if stop.is_set():
            return
        try:
            out = fn(x)
            tmp = d / f"{x}.tmp"
            tmp.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            tmp.rename(d / f"{x}.json")
            done[0] += 1
        except Exception as e:
            done[1] += 1
            if done[1] <= 10:
                print("失败", x, e, flush=True)
        if sum(done) % 200 == 0:
            print(f"{name} {sum(done)}/{len(todo)} 失败 {done[1]} {time.time() - t0:.0f}s", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    print(f"{name} 结束：成功 {done[0]}，失败 {done[1]}，{time.time() - t0:.0f}s" + ("（被限流，已停）" if stop.is_set() else ""), flush=True)


def days(start="2016-01-01"):
    d = pd.to_datetime(store.read_meta("index")["date"])
    return [f"{x:%Y-%m-%d}" for x in d if x >= pd.Timestamp(start)]


def f_etf(d):
    j = get(f"{SSE}commonQuery.do?isPagination=true&pageHelp.pageSize=10000&pageHelp.pageNo=1&pageHelp.beginPage=1&pageHelp.cacheSize=1&pageHelp.endPage=1"
            f"&sqlId=COMMON_SSE_ZQPZ_ETFZL_XXPL_ETFGM_SEARCH_L&STAT_DATE={d}", "https://www.sse.com.cn/").json()
    return [[x["SEC_CODE"], x["SEC_NAME"], x["ETF_TYPE"], float(x["TOT_VOL"])] for x in j.get("result") or []]


def f_margin(d):
    out, p, n = [], 1, 1
    while p <= n:
        ph = get(f"{SSE}marketdata/tradedata/queryMargin.do?isPagination=true&tabType=mxtype&detailsDate={d.replace('-', '')}&stockCode=&beginDate=&endDate="
                 f"&pageHelp.pageSize=3000&pageHelp.pageNo={p}&pageHelp.beginPage={p}&pageHelp.cacheSize=1&pageHelp.endPage={p}", "https://www.sse.com.cn/").json()["pageHelp"]
        out += [[x["stockCode"], float(x["rzye"] or 0), float(x["rzmre"] or 0)] for x in ph["data"] or []]
        n, p = int(ph.get("pageCount") or 1), p + 1
    return out


def f_total(y):
    a, b = f"{y}0101", f"{y}1231"
    j = get(f"{SSE}marketdata/tradedata/queryMargin.do?isPagination=true&beginDate={a}&endDate={b}&tabType=&stockCode=&pageHelp.pageSize=5000&pageHelp.pageNo=1"
            f"&pageHelp.beginPage=1&pageHelp.cacheSize=1&pageHelp.endPage=5", "https://www.sse.com.cn/").json()
    return [[x["opDate"], float(x["rzye"]), float(x["rzmre"] or 0)] for x in j.get("result") or []]


def f_stock(c):
    j = get("https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_qsfx_zjlrqs?page=1&num=2720&sort=opendate&asc=0"
            f"&daima={c}", "https://vip.stock.finance.sina.com.cn/", pause=0.3).json()
    return [[x["opendate"], round(float(x["netamount"] or 0)), round(float(x["r0_net"] or 0))] for x in j or [] if x["opendate"] >= "2016-06-01"]


def f_real(c):
    j = get("https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_qsfx_zjlrqs?page=1&num=2720&sort=opendate&asc=0"
            f"&daima={c}", "https://vip.stock.finance.sina.com.cn/", pause=0.3).json()
    o = []
    for x in j or []:
        if x["opendate"] < "2016-01-01":
            continue
        ra, na = float(x["ratioamount"] or 0), float(x["netamount"] or 0)
        o.append([x["opendate"], float(x["trade"] or 0), float(x["turnover"] or 0), round(na / ra) if abs(ra) > 2e-4 else None])     # 换手单位：万分之一
    return o


def f_price(c):
    df = sources.ths_kline(f"sh_{c}", "00", "2016-01-01")
    time.sleep(0.5)
    return [[f"{r.date:%Y-%m-%d}", float(r.close)] for r in df.itertuples()]


if __name__ == "__main__":
    k = sys.argv[1]
    if k == "etf":
        run("etf", days(), f_etf, 3)
    elif k == "margin":
        run("total", list(range(2016, 2027)), f_total, 1)
        run("margin", days("2016-10-01")[::5], f_margin, 2)
    elif k == "stock":
        u = store.read_meta("universe")["code"].tolist()
        cy = ("300", "301", "302")
        run("stock", sorted((c for c in u if c[:2] in ("sh", "sz")), key=lambda c: c[2:5] in cy), f_stock, 4)
    elif k == "real":
        run("real", store.read_meta("universe")["code"].tolist(), f_real, 4)
    elif k == "price":
        run("price", json.loads((DIR / "need_price.json").read_text()), f_price, 2)
