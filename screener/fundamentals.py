"""基本面数据（全部免费）：

同花顺 basic.10jqka.com.cn（每只股票 3 个请求）：
  - api/stock/finance/{代码}_main.json   单季度：扣非净利润、净利润、营业总收入
  - api/stock/finance/{代码}_debt.json   资产负债表：商誉、归母净资产
  - {代码}/holder.html                    股东户数历史；十大股东"质押占其直接持股比"
  - {代码}/event.html                     业绩预告
新浪 vip.stock.finance.sina.com.cn：全市场限售股解禁日历

同花顺没有财报公告日期。回测时按法定披露截止日使用（avail_date）：
  一季报 4/30、半年报 8/31、三季报 10/31、年报次年 4/30。
"""
from __future__ import annotations

import json
import re
import time

import numpy as np
import pandas as pd

from .sources import _get

BASIC = "https://basic.10jqka.com.cn/"
REF = {"Referer": "http://basic.10jqka.com.cn/"}


def amount(s) -> float:
    """'198.61亿' / '-5432.1万' / '1.2' / '--' → 元（float）。"""
    if s is None or s is False:
        return np.nan
    s = str(s).strip().replace(",", "")
    if s in ("", "--", "-", "False", "None"):
        return np.nan
    mult = 1.0
    if s.endswith("万亿"):
        mult, s = 1e12, s[:-2]
    elif s.endswith("亿"):
        mult, s = 1e8, s[:-1]
    elif s.endswith("万"):
        mult, s = 1e4, s[:-1]
    s = s.rstrip("%元股户")
    try:
        return float(s) * mult
    except ValueError:
        return np.nan


def avail_date(period: pd.Timestamp) -> pd.Timestamp:
    """报告期 → 最晚披露日（法定截止日）。"""
    p = pd.Timestamp(period)
    if p.month == 3:
        return pd.Timestamp(p.year, 4, 30)
    if p.month == 6:
        return pd.Timestamp(p.year, 8, 31)
    if p.month == 9:
        return pd.Timestamp(p.year, 10, 31)
    return pd.Timestamp(p.year + 1, 4, 30)


def _flash(code6: str, kind: str) -> dict:
    r = _get(BASIC + f"api/stock/finance/{code6}_{kind}.json", headers=REF, retries=5)
    return json.loads(r.json()["flashData"])


def _rows(f: dict, key: str, wanted: dict[str, str]) -> pd.DataFrame:
    titles = [t[0] if isinstance(t, list) else t for t in f["title"]]
    tab = f[key]
    periods = pd.to_datetime(tab[0], errors="coerce")
    out = {"period": periods}
    for col, name in wanted.items():
        cand = [i for i, t in enumerate(titles) if t.lstrip("*") == name]
        out[col] = [amount(x) for x in tab[cand[0]]] if cand else [np.nan] * len(periods)
    return pd.DataFrame(out).dropna(subset=["period"])


def ths_income(code: str) -> pd.DataFrame:
    """单季度：period, dedt_q(扣非净利润), np_q(净利润), rev_q(营业总收入)。"""
    f = _flash(code[2:], "main")
    return _rows(f, "simple", {"dedt_q": "扣非净利润", "np_q": "净利润", "rev_q": "营业总收入"})


def ths_balance(code: str) -> pd.DataFrame:
    """period, goodwill(商誉), equity(归母净资产)。"""
    f = _flash(code[2:], "debt")
    return _rows(f, "report", {"goodwill": "商誉", "equity": "归属于母公司所有者权益合计"})


def _text(html: str) -> str:
    html = re.sub(r"<script.*?</script>", " ", html, flags=re.S)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).replace("&nbsp", " ")


def ths_holder(code: str) -> tuple[pd.DataFrame, float | None, str | None]:
    """返回 (股东户数历史 date/holders, 持股≥5%的十大股东中最高的质押比例, 十大股东报告期)。"""
    html = _get(BASIC + f"{code[2:]}/holder.html", headers=REF, retries=5).content.decode("gbk", errors="ignore")
    hold = pd.DataFrame(columns=["date", "holders"])
    m = re.search(r'(\[\["\d{4}-\d{2}-\d{2}","\d+","[^"]*","\\u80a1\\u4e1c\\u4eba\\u6570"\].*?\]\])', html)
    if m:
        arr = json.loads(m.group(1))
        hold = pd.DataFrame({"date": pd.to_datetime([a[0] for a in arr]), "holders": [float(a[1]) for a in arr]})
    pledge, asof = None, None
    k = html.find('id="ther_1"')
    if k > 0:
        seg = html[k:k + 20000]
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", seg, flags=re.S)
        head = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", rows[0], flags=re.S)] \
            if rows else []
        if "质押占其直接持股比" in head and "占总股本比例" in head:
            ip, iw = head.index("质押占其直接持股比"), head.index("占总股本比例")
            vals = []
            for r in rows[1:]:
                cells = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip()
                         for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", r, flags=re.S)]
                if len(cells) <= max(ip, iw):
                    continue
                w = amount(cells[iw])
                p = 0.0 if "无" in cells[ip] else amount(cells[ip])
                if w >= 5 and np.isfinite(p):
                    vals.append(p / 100)
            pledge = max(vals) if vals else 0.0
        elif "占总股本比例" in head:      # 没有质押列 = 十大股东都没有质押
            pledge = 0.0
        ma = re.search(r'id="ther_1".{0,3000}?(\d{4}-\d{2}-\d{2})', html[k - 3000:k + 200], flags=re.S)
        asof = ma.group(1) if ma else None
    return hold, pledge, asof


_PERIOD = {"一季报": 3, "中报": 6, "三季报": 9, "年报": 12}


def ths_forecast(code: str) -> pd.DataFrame:
    """业绩预告：ann_date, period, np_low, np_high（元，归母净利润）, text。"""
    html = _get(BASIC + f"{code[2:]}/event.html", headers=REF, retries=5).content.decode("gbk", errors="ignore")
    t = _text(html)
    rows = []
    for m in re.finditer(r"(\d{4}-\d{2}-\d{2})\s*业绩预告：\s*预计(一季报|中报|三季报|年报)业绩：(.{0,80})", t):
        ann = pd.Timestamp(m.group(1))
        q = _PERIOD[m.group(2)]
        year = ann.year - 1 if q == 12 and ann.month <= 6 else ann.year
        body = m.group(3)
        nums = re.findall(r"净利润\s*(-?[\d.]+(?:万亿|亿|万)?)元?(?:至(-?[\d.]+(?:万亿|亿|万)?)元)?", body)
        lo = hi = np.nan
        if nums:
            lo = amount(nums[0][0])
            hi = amount(nums[0][1]) if nums[0][1] else lo
        rows.append({"ann_date": ann, "period": pd.Timestamp(year, q, 1) + pd.offsets.MonthEnd(0),
                     "np_low": min(lo, hi), "np_high": max(lo, hi), "text": body[:60]})
    return pd.DataFrame(rows, columns=["ann_date", "period", "np_low", "np_high", "text"])


def sina_unlocks(bdate: str, edate: str) -> pd.DataFrame:
    """全市场解禁日历：code, date, shares(股), mv(元，解禁股流通市值), ann_date。"""
    out = []
    p = 1
    while True:
        url = ("https://vip.stock.finance.sina.com.cn/q/go.php/vInvestConsult/kind/xsjj/index.phtml"
               f"?bdate={bdate}&edate={edate}&searchType=date&num=60&p={p}")
        for k in range(3):                 # 不满 60 行可能是最后一页，也可能是网站漏给：再问两次确认
            html = _get(url, retries=4).content.decode("gbk", errors="ignore")
            i = html.find('id="dataTable"')
            rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html[i:], flags=re.S) if i > 0 else []
            if len(rows) > 60:             # 含表头
                break
            time.sleep(1 + k)
        got = 0
        for r in rows:
            c = [re.sub(r"<[^>]+>", "", x).strip() for x in re.findall(r"<td[^>]*>(.*?)</td>", r, flags=re.S)]
            if len(c) < 7 or not re.fullmatch(r"\d{6}", c[0]):
                continue
            got += 1
            out.append({"code": c[0], "date": c[2], "shares": amount(c[3]) * 1e4, "mv": amount(c[4]) * 1e8,
                        "ann_date": c[6]})
        if got < 60 or p > 2000:
            break
        p += 1
    df = pd.DataFrame(out, columns=["code", "date", "shares", "mv", "ann_date"])
    if df.empty:
        return df
    df["code"] = df["code"].map(lambda s: ("sh" if s[0] in "569" else "sz" if s[0] in "03" else "bj") + s)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["ann_date"] = pd.to_datetime(df["ann_date"], errors="coerce")
    return df.dropna(subset=["date"]).drop_duplicates()
