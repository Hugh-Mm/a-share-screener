"""下载"规则没见过的数据"：2010–2016 年的老行情，和 2017 年以来退市的股票（研究用，可中断后继续；放缓存目录，不进仓库）。

    python scripts/oos_fetch.py dead_list          # 找出退市股：逐个代码问行情，不在现有股票池里的就是
    python scripts/oos_fetch.py raw|hfq            # 同花顺：不复权 / 后复权日线（在市股票，2010-01 ~ 2016-12）
    python scripts/oos_fetch.py real               # 新浪：每天真实收盘价、换手率、成交额（2010-03 起，含退市股全程）
    python scripts/oos_fetch.py fin                # 同花顺：全部历史单季财报 + 净资产（含退市股）
    python scripts/oos_fetch.py cap                # 同花顺：2016 年底以后上市的公司，每个报告期的总股本
    python scripts/oos_fetch.py dead_k|dead_bonus  # 腾讯：退市股不复权 / 后复权日线；同花顺：退市股分红记录
    python scripts/oos_fetch.py pre_raw|pre_bonus|pre_equity|pre_dead   # 2005–2010 年（含 2007 年大涨、2008 年大跌）：日线、分红、流通股本变动、退市股日线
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


def f_cap(c):
    """只要每个报告期的总股本（2016 年底以后上市的，算当时总市值用）。"""
    return fundamentals._rows(fundamentals._flash(c[2:], "debt"), "report", {"cap": "实收资本（或股本）"}).sort_values("period")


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


# ---------------------------------------------------------------- 2005–2010 年
PRE0, PRE1 = "2004-06-01", "2010-12-31"


def pre_codes(dead: bool) -> list[str]:
    """2010 年底前上市的。dead=True：现在已经退市的（含新浪没有数据、2010 年 3 月以前就退市的）。"""
    dl = set(dead_codes())
    out = []
    for c in (sorted(dl) if dead else old_codes()):
        f = DIR / "real" / f"{c}.parquet"
        d = pd.read_parquet(f, columns=["date"])["date"] if f.exists() else pd.Series(dtype=str)
        if (dead and d.empty and not c.startswith(("sz3", "sh688", "sh603", "sh605"))) or (len(d) and d.min() <= PRE1):
            out.append(c)
    return out


def f_pre_raw(c):
    x = sources.ths_kline(f"hs_{c[2:]}", "00", PRE0)
    return x[x.date <= PRE1] if len(x) else pd.DataFrame(columns=["date", "open", "close", "high", "low", "volume"])


def f_pre_equity(c):
    """同花顺股本页：每次变动的日期、原因、A 股总股本、流通 A 股（股）。"""
    import re
    h = sources._get(f"https://basic.10jqka.com.cn/{c[2:]}/equity.html", headers=fundamentals.REF, retries=4).content.decode("gbk", errors="ignore")
    i = h.find('id="stockchange"')
    h = h[i:] if i > 0 else h[h.find("历次股本变动"):]

    def num(t, all_=None):
        m = re.match(r"([\d.]+)(亿|万)?", t)
        return float(m.group(1)) * {"亿": 1e8, "万": 1e4, None: 1.0}[m.group(2)] if m else (all_ if "全流通" in t else float("nan"))
    o = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", h, flags=re.S):
        t = [re.sub(r"<[^>]+>|\s+", "", x) for x in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.S)]
        if len(t) >= 4 and re.match(r"\d{4}-\d\d-\d\d", t[0]):
            o.append((t[0], t[1], num(t[2]), num(t[3], num(t[2]))))
    if not o:
        raise RuntimeError("没有股本变动表")
    return pd.DataFrame(o, columns=["date", "why", "total_a", "float_a"])


def f_pre_dead(c):
    """腾讯的不复权日线。限流很严，一次只发一个请求，隔 2.5 秒。"""
    out = []
    for a, b in (("2005-06-01", "2007-12-31"), ("2008-01-01", "2010-12-31")):
        out.append(sources._kline(c, a, b, 640 if a < "2008" else 730, ""))
        time.sleep(2.5)
    x = pd.concat([o for o in out if len(o)]) if any(len(o) for o in out) else pd.DataFrame(columns=["date", "open", "close", "high", "low", "volume"])
    return x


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
    elif k == "cap":
        pull("cap", sorted(set(store.read_meta("universe")["code"]) - set(old_codes()) - set(dead_codes())), f_cap, 5, .05)
    elif k == "dead_k":
        pull("dead_k", dead_codes(), f_dead_k, 2)
    elif k == "dead_bonus":
        pull("dead_bonus", dead_codes(), f_dead_bonus, 3)
    elif k == "pre_raw":
        pull(k, pre_codes(False), f_pre_raw, 3)
    elif k == "pre_bonus":
        t = DIR / "pre_b"
        (t / "bonus").mkdir(parents=True, exist_ok=True)
        import fix_adjust

        def fb(c):
            fix_adjust.fetch_bonus(c, t)
            return pd.read_parquet(t / "bonus" / f"{c}.parquet")
        pull(k, pre_codes(False) + pre_codes(True), fb, 3)
    elif k == "pre_equity":
        pull(k, sorted(set(old_codes()) | set(dead_codes())), f_pre_equity, 3)          # 2015 年以前没有解禁日历，也从这里推
    elif k == "pre_dead":
        pull(k, pre_codes(True), f_pre_dead, 1)
    elif k == "pre_raw2":            # 同花顺限流时，腾讯从名单末尾往前帮忙下载同样的不复权日线
        def fr(c):
            f = DIR / "pre_raw" / f"{c}.parquet"
            return pd.read_parquet(f) if f.exists() else f_pre_dead(c)
        pull("pre_raw", pre_codes(False)[::-1], fr, 1)
    elif k == "pre_raw3":            # 再从中间开一路
        def fm(c):
            f = DIR / "pre_raw" / f"{c}.parquet"
            return pd.read_parquet(f) if f.exists() else f_pre_raw(c)
        q = [c for c in pre_codes(False) if not (DIR / "pre_raw" / f"{c}.parquet").exists()]
        pull("pre_raw", q[len(q) // 2:] + q[:len(q) // 2], fm, 3)
    elif k == "pre_hfq":             # 配过股的（除权参考价只能从后复权里看出来）
        q = []
        for c in pre_codes(False):
            f = DIR / "pre_equity" / f"{c}.parquet"
            e = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["why", "date"])
            if (e["why"].str.contains("配股") & (e["date"] >= "2005-06-01") & (e["date"] <= "2011-03-31")).any():
                q.append(c)
        pull(k, q, lambda c: sources.ths_kline(f"hs_{c[2:]}", "02", PRE0).query("date <= @PRE1"), 3)
