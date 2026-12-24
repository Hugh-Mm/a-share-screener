"""数据源：腾讯行情 / K线，新浪股票列表与申万行业，上交所/深交所融资融券，东方财富资金流。

所有函数失败时抛出异常或返回空结果，由调用方决定是否跳过。
"""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}

_session = requests.Session()
_session.headers.update(UA)


_lock = threading.Lock()
_next_slot: dict[str, float] = {}
# 每个域名两次请求的最小间隔（秒）。腾讯K线接口请求太快会被防火墙拦截（返回 501），所以限速。
RATE = {"web.ifzq.gtimg.cn": 0.2, "qt.gtimg.cn": 0.1, "d.10jqka.com.cn": 0.12, "basic.10jqka.com.cn": 0.08}
WAF_WAIT = 90  # 被拦截后等待秒数


def _throttle(url: str) -> None:
    host = url.split("/")[2]
    gap = RATE.get(host)
    if not gap:
        return
    with _lock:
        now = time.monotonic()
        slot = max(now, _next_slot.get(host, 0.0))
        _next_slot[host] = slot + gap
    if slot > now:
        time.sleep(slot - now)


def _get(url: str, *, headers: dict | None = None, timeout: float = 15, retries: int = 3) -> requests.Response:
    last = None
    for i in range(retries):
        _throttle(url)
        try:
            r = _session.get(url, headers=headers, timeout=timeout)
            if r.status_code == 200:
                return r
            last = RuntimeError(f"HTTP {r.status_code} {url}")
            if r.status_code == 501 and "waf" in r.text[:500]:     # 被防火墙拦截：整体暂停
                host = url.split("/")[2]
                with _lock:
                    _next_slot[host] = max(_next_slot.get(host, 0.0), time.monotonic() + WAF_WAIT)
                print(f"[限流] {host} 被拦截，暂停 {WAF_WAIT} 秒", flush=True)
                continue
        except requests.RequestException as e:  # 网络错误重试
            last = e
        time.sleep(1.5 * (i + 1))
    raise last  # type: ignore[misc]


# ---------------------------------------------------------------- 代码工具

def norm_code(code: str | int) -> str:
    """'600519' -> 'sh600519'；已带前缀的原样返回。"""
    s = str(code).strip().lower()
    if s[:2] in ("sh", "sz", "bj"):
        return s
    s = s.zfill(6)
    if s[0] in "569":
        return "sh" + s
    if s[0] in "03":
        return "sz" + s
    return "bj" + s


def limit_pct(code: str, name: str = "") -> float:
    """涨跌停幅度（近似）：北交所 30%，科创板/创业板 20%（创业板含 302 开头），ST 5%，其余 10%。"""
    if code.startswith("bj"):
        return 0.30
    if "ST" in name.upper():
        return 0.05
    c = code[2:]
    if c.startswith(("688", "689", "300", "301", "302")):
        return 0.20
    return 0.10


# ---------------------------------------------------------------- 股票列表（新浪）

SINA_API = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"


def sina_node_members(node: str, page_size: int = 100) -> pd.DataFrame:
    """返回某个新浪节点（如 hs_a、sw1_770000）的全部成员：code, name。"""
    cnt = int(json.loads(_get(SINA_API + f"Market_Center.getHQNodeStockCount?node={node}").text))
    pages = (cnt + page_size - 1) // page_size
    rows = []
    for p in range(1, pages + 1):
        url = (SINA_API + f"Market_Center.getHQNodeData?page={p}&num={page_size}"
               f"&sort=symbol&asc=1&node={node}")
        want = page_size if p < pages else 1        # 除了最后一页，每页都该是满的；新浪偶尔回一个空页，状态码却正常
        for k in range(4):
            data = json.loads(_get(url).text or "[]") or []
            if len(data) >= want:
                break
            time.sleep(1 + 2 * k)
        else:
            raise RuntimeError(f"新浪 {node} 第 {p}/{pages} 页只回了 {len(data)} 只")
        rows.extend({"code": d["symbol"], "name": d["name"]} for d in data)
        time.sleep(0.2)
    return pd.DataFrame(rows).drop_duplicates("code")


def universe() -> pd.DataFrame:
    """沪深A股列表（不含北交所）。"""
    df = sina_node_members("hs_a")
    df = df[df["code"].str[:2].isin(["sh", "sz"])]
    return df.reset_index(drop=True)


def merge_universe(old: pd.DataFrame, new: pd.DataFrame, alive) -> pd.DataFrame:
    """用新列表更新旧列表。新列表里没有、但今天还有行情的（alive）保留：列表漏了一页时，不会把那一页的股票弄丢。"""
    keep = old[~old["code"].isin(set(new["code"])) & old["code"].isin(set(alive))]
    if len(keep):
        print(f"股票列表里少了 {len(keep)} 只今天还有行情的，保留：", keep["code"].tolist()[:10], flush=True)
    return pd.concat([new, keep[new.columns]]).drop_duplicates("code").sort_values("code").reset_index(drop=True)


def sw_members(level: int = 1) -> pd.DataFrame:
    """申万某一级的行业成员：code, name（行业名）。level = 1 / 2 / 3。"""
    raw = _get(SINA_API + "Market_Center.getHQNodes").text
    nodes = re.findall(r'\["([^"\]]+)","","(sw%d_\d+)"\]' % level, raw)
    nodes = [(json.loads(f'"{n}"'), k) for n, k in nodes]
    out = []
    for name, key in nodes:
        try:
            m = sina_node_members(key)
        except Exception:
            continue
        m["name"] = name
        out.append(m[["code", "name"]])
    if not out:
        return pd.DataFrame(columns=["code", "name"])
    return pd.concat(out).drop_duplicates("code").reset_index(drop=True)


def sw1_industries() -> pd.DataFrame:
    """申万一级 + 二级：code, industry（一级）, sw2（二级）。"""
    one = sw_members(1).rename(columns={"name": "industry"})
    try:
        two = sw_members(2).rename(columns={"name": "sw2"})
        one = one.merge(two, on="code", how="left")
    except Exception:
        one["sw2"] = None
    return one


# ---------------------------------------------------------------- 实时行情（腾讯）

def quotes(codes: list[str], batch: int = 60) -> pd.DataFrame:
    """腾讯实时行情。返回原始（不复权）价格。

    列：code, name, price, prev_close, open, high, low, volume(手), amount(元),
        ts(行情时间), limit_up, limit_down, float_mv(流通市值，元), float_shares(流通股本，股)
    """
    def one(chunk: list[str]) -> list[dict]:
        r = _get("https://qt.gtimg.cn/q=" + ",".join(chunk))
        text = r.content.decode("gbk", errors="ignore")
        rows = []
        for line in text.split(";"):
            if '="' not in line:
                continue
            key, body = line.split('="', 1)
            f = body.strip().rstrip('"').split("~")
            if len(f) < 49:
                continue
            code = key.strip().split("v_")[-1]

            def num(i):
                try:
                    return float(f[i])
                except (ValueError, IndexError):
                    return float("nan")
            rows.append({
                "code": code, "name": f[1], "price": num(3), "prev_close": num(4), "open": num(5),
                "high": num(33), "low": num(34), "volume": num(36), "amount": num(37) * 1e4,
                "ts": f[30], "limit_up": num(47), "limit_down": num(48),
                "float_mv": num(44) * 1e8, "float_shares": num(72) if len(f) > 72 else float("nan"),
                "total_shares": num(73) if len(f) > 73 else float("nan"),
            })
        return rows

    rows: list[dict] = []
    left, size = list(dict.fromkeys(codes)), batch
    for k in range(3):                          # 接口偶尔整批不返回：没拿到的缩小批次再要两次（退市股一直要不到，属正常）
        with ThreadPoolExecutor(4) as ex:
            for res in ex.map(one, [left[i:i + size] for i in range(0, len(left), size)]):
                rows.extend(res)
        got = {r["code"] for r in rows}
        left, size = [c for c in left if c not in got], 20
        if not left:
            break
        time.sleep(1 + k)
    if left:
        print(f"行情缺 {len(left)} 只：", left[:10], flush=True)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["dt"] = pd.to_datetime(df["ts"], format="%Y%m%d%H%M%S", errors="coerce")
    # 成交量统一成"手"：科创板等返回的是"股"。用 成交额/(成交量×价格) 判断：≈1 是股，≈100 是手
    ratio = df["amount"] / (df["volume"] * df["price"])
    in_shares = ratio < 10
    df.loc[in_shares, "volume"] = df.loc[in_shares, "volume"] / 100
    return df


# ---------------------------------------------------------------- 日K线（腾讯）

KLINE = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={code},day,{start},{end},{n},{fq}"


def _kline(code: str, start: str, end: str, n: int, fq: str) -> pd.DataFrame:
    r = _get(KLINE.format(code=code, start=start, end=end, n=n, fq=fq), retries=6)
    d = r.json().get("data", {})
    d = d.get(code) if isinstance(d, dict) else None
    if not d:
        return pd.DataFrame()
    rows = d.get(f"{fq}day") or d.get("day") or []
    rows = [x[:6] for x in rows]
    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume"])
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    for c in ["open", "close", "high", "low", "volume"]:
        df[c] = df[c].astype(float)
    return df


def hfq_history(code: str, start: str = "2016-01-01", end: str | None = None) -> pd.DataFrame:
    """后复权日K线。接口每次最多 640 根，从最近往前按 2.5 年一段取；
    某段开头明显晚于该段起点（说明股票是这段时间才上市的）就不再往前取。"""
    end = end or date.today().isoformat()
    s_all = pd.Timestamp(start)
    e = pd.Timestamp(end)
    parts = []
    while e >= s_all:
        s = max(e - pd.DateOffset(months=30) + pd.Timedelta(days=1), s_all)
        p = _kline(code, s.date().isoformat(), e.date().isoformat(), 640, "hfq")
        if not p.empty:
            parts.append(p)
        if p.empty or p["date"].iloc[0] > s + pd.Timedelta(days=30):
            break
        e = s - pd.Timedelta(days=1)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts).drop_duplicates("date").sort_values("date").reset_index(drop=True)


def ths_hfq_history(code: str, start: str = "2016-01-01") -> pd.DataFrame:
    """同花顺后复权全部历史（一次请求）。和腾讯后复权数值一致；成交量换算成"手"。"""
    return ths_kline(f"hs_{code[2:]}", "02", start)


def index_history(start: str = "2016-01-01") -> pd.DataFrame:
    """沪深300 日线（同花顺，失败时用腾讯）。"""
    try:
        df = ths_kline("zs_1B0300", "00", start)
        if not df.empty:
            return df
    except Exception:
        pass
    parts = [raw_history("sh000300", n=2000, start=start, end="2019-12-31"),
             raw_history("sh000300", n=2000, start="2020-01-01", end=date.today().isoformat())]
    parts = [p for p in parts if not p.empty]        # 空表会把日期列变成 object，后面按周聚合会崩
    if not parts:
        return pd.DataFrame({"date": pd.to_datetime([]), **{k: pd.Series(dtype=float) for k in
                                                            ("open", "close", "high", "low", "volume")}})
    return pd.concat(parts).drop_duplicates("date").sort_values("date").reset_index(drop=True)


def ths_kline(ths_code: str, fq: str, start: str = "2016-01-01") -> pd.DataFrame:
    """同花顺日K线全部历史。fq: 00 不复权，02 后复权。"""
    url = f"https://d.10jqka.com.cn/v6/line/{ths_code}/{fq}/all.js"
    r = _get(url, headers={"Referer": "http://stockpage.10jqka.com.cn/"}, retries=8)
    s = r.text
    j = json.loads(s[s.index("(") + 1: s.rindex(")")])
    if not j.get("price"):
        return pd.DataFrame()
    pr = [int(x) for x in j["price"].split(",")]
    vol = j["volumn"].split(",")
    mmdd = j["dates"].split(",")
    years = [y for y, n in j["sortYear"] for _ in range(n)]
    pf = float(j["priceFactor"])
    n = len(mmdd)
    if len(years) > n:          # 年份计数有时比数据多 1（最后一年），从末尾截掉
        years = years[:n]
    if not (len(pr) == 4 * n and len(vol) == n and len(years) == n):
        raise ValueError(f"同花顺数据长度不一致 {ths_code}")
    dates = pd.to_datetime([f"{y}{d}" for y, d in zip(years, mmdd)], format="%Y%m%d")
    if not dates.is_monotonic_increasing:
        raise ValueError(f"同花顺日期不连续 {ths_code}")
    df = pd.DataFrame({
        "date": dates,
        "low": pr[0::4], "open": pr[1::4], "high": pr[2::4], "close": pr[3::4],
        "volume": pd.to_numeric(vol, errors="coerce") / 100,
    })
    for c in ("open", "high", "close"):
        df[c] = df["low"] + df[c]
    for c in ("low", "open", "high", "close"):
        df[c] = df[c] / pf
    df = df[df["date"] >= pd.Timestamp(start)]
    return df[["date", "open", "close", "high", "low", "volume"]].reset_index(drop=True)


def ths_recent(ths_code: str, fq: str = "00") -> pd.DataFrame:
    """同花顺最近 140 个交易日的日线（比 ths_kline 小得多、快得多）。成交量换算成"手"。"""
    r = _get(f"https://d.10jqka.com.cn/v6/line/{ths_code}/{fq}/last.js", headers={"Referer": "http://stockpage.10jqka.com.cn/"}, retries=1, timeout=8)
    s = r.text
    x = [d.split(",")[:6] for d in (json.loads(s[s.index("(") + 1: s.rindex(")")]).get("data") or "").split(";") if d]
    df = pd.DataFrame(x, columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["volume"] /= 100
    return df.dropna(subset=["close"])[["date", "open", "close", "high", "low", "volume"]].reset_index(drop=True)


def raw_history(code: str, n: int = 640, start: str = "", end: str = "") -> pd.DataFrame:
    """不复权日K线（指数也用这个）。"""
    return _kline(code, start, end, n, "")


# ---------------------------------------------------------------- 融资融券（上交所 / 深交所）

def sse_margin(day: date) -> pd.DataFrame:
    """上交所某日融资融券明细：code, rzye(融资余额)。"""
    data: list[dict] = []
    page, pages = 1, 1
    while page <= pages:
        url = ("https://query.sse.com.cn/marketdata/tradedata/queryMargin.do?isPagination=true"
               f"&tabType=mxtype&detailsDate={day:%Y%m%d}&stockCode=&beginDate=&endDate="
               f"&pageHelp.pageSize=1000&pageHelp.pageNo={page}&pageHelp.beginPage={page}"
               f"&pageHelp.cacheSize=1&pageHelp.endPage={page}")
        ph = _get(url, headers={"Referer": "https://www.sse.com.cn/"}).json()["pageHelp"]
        data.extend(ph["data"] or [])
        pages = int(ph.get("pageCount") or 1)
        page += 1
    return pd.DataFrame({"code": ["sh" + d["stockCode"] for d in data],
                         "rzye": [float(d["rzye"] or 0) for d in data]})


def szse_margin(day: date) -> pd.DataFrame:
    """深交所某日融资融券明细：code, rzye。"""
    rows = []
    page = 1
    while True:
        url = ("https://www.szse.cn/api/report/ShowReport/data?SHOWTYPE=JSON&CATALOGID=1837_xxpl"
               f"&TABKEY=tab2&txtDate={day:%Y-%m-%d}&PAGENO={page}")
        js = _get(url, timeout=10, retries=2).json()
        tab = next((t for t in js if t.get("metadata", {}).get("tabkey") == "tab2"), None)
        if not tab or not tab.get("data"):
            break
        for d in tab["data"]:
            code = re.sub(r"<.*?>", "", str(d.get("zqdm", "")))
            val = str(d.get("jrrzye", "0")).replace(",", "")
            try:
                rows.append({"code": "sz" + code, "rzye": float(val) * 1e4})
            except ValueError:
                pass
        pagecount = tab["metadata"].get("pagecount", 1)
        if page >= pagecount:
            break
        page += 1
        time.sleep(0.2)
    return pd.DataFrame(rows, columns=["code", "rzye"])


# ---------------------------------------------------------------- 资金流（东方财富，仅作参考）

def eastmoney_flow(code: str, days: int = 5) -> float | None:
    """最近 days 天主力净流入合计（元）。失败返回 None。"""
    secid = ("1." if code.startswith("sh") else "0.") + code[2:]
    for host in ("push2his.eastmoney.com", "push2.eastmoney.com"):
        url = (f"https://{host}/api/qt/stock/fflow/daykline/get?lmt={days}&klt=101"
               f"&secid={secid}&fields1=f1,f2,f3,f7&fields2=f51,f52,f53,f54,f55,f56")
        try:
            js = _get(url, timeout=8, retries=1).json()
            kl = (js.get("data") or {}).get("klines") or []
            if kl:
                return sum(float(x.split(",")[1]) for x in kl)
        except Exception:
            continue
    return None


def now_bj() -> datetime:
    """北京时间（不依赖机器时区）。"""
    return datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=8)
