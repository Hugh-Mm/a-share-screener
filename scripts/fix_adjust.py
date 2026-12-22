"""把仓库里的"后复权"日线重建成标准的乘法复权（分红再投入）。

问题：同花顺 / 腾讯给的后复权价格对分红用的是"加法"（把历年每股分红直接加到价格上），
     用它算涨跌幅会把高分红股票的波动和收益算小（工商银行日涨跌约被算小 40%），个别股票甚至出现负价格。
做法：
  1. 下载每只股票的不复权日线（同花顺 fq=00）和分红送转记录（同花顺 F10 分红页）
  2. 平常日子：真实涨跌 = 不复权收盘 / 前一天不复权收盘 - 1
  3. 除权除息日（取方案"实施"的 A 股除权除息日）：
       每股派现 c、每股送转 q（10 送 3 转 4 → q = 0.7）
       除权参考价 = (前收 - c) / (1 + q)；同花顺的不复权数据有时已经按送转调整过前面的价格，
       这时参考价 = 前收 - c / (1 + q)。两种算法取落在涨跌停范围内的那个
       真实涨跌 = 今天不复权收盘 / 除权参考价 - 1
  4. 不在除权日、但单日涨跌超出涨跌停（按非 ST 幅度）2 个点以上的：源后复权的涨跌合理就用它（多为配股），
     否则保留不复权涨跌（如重整复牌不设涨跌停）；
     新股上市前 5 个交易日不检查
  5. 连乘得到新的后复权收盘（起点 = 第一天的不复权价），当天开高低按同一个复权因子换算
  6. 更新 data/meta/factors.parquet（复权因子 = 新后复权收盘 / 不复权收盘）

    python scripts/fix_adjust.py --cache .cache/fix              # 下载 + 重建（可中断，重跑从缓存继续）
    python scripts/fix_adjust.py --cache .cache/fix --check      # 只算样例股票，不写文件
    python scripts/fix_adjust.py --cache .cache/fix --dry        # 全部重建但不写回，看统计
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from screener import sources, store  # noqa: E402

SAMPLES = ["sh601398", "sh600519", "sh600595", "sh601088", "sz000001", "sh603156", "sz300750", "sh688981"]
CHINEXT_CHANGE = pd.Timestamp("2020-08-24")


# ------------------------------------------------------------------ 下载

def fetch_raw(code: str, cache: Path) -> None:
    out = cache / "raw" / f"{code}.parquet"
    if out.exists():
        return
    df = sources.ths_kline(f"hs_{code[2:]}", "00", "2016-01-01")
    cols = ["date", "open", "high", "low", "close"]
    (df[cols] if not df.empty else pd.DataFrame(columns=cols)).to_parquet(out, index=False)


def parse_plan(s: str) -> tuple[float, float]:
    """'10送3转4派1.5元(含税)' → (每股派现 0.15, 每股送转 0.7)。"""
    def num(pat):
        m = re.search(pat, s)
        return float(m.group(1)) if m else 0.0
    base = num(r"^(\d+(?:\.\d+)?)") or 10.0
    cash = num(r"派(\d+(?:\.\d+)?)")
    q = num(r"送(\d+(?:\.\d+)?)") + num(r"转(?:增)?(\d+(?:\.\d+)?)")
    return cash / base, q / base


def fetch_bonus(code: str, cache: Path) -> None:
    out = cache / "bonus" / f"{code}.parquet"
    if out.exists():
        return
    r = sources._get(f"https://basic.10jqka.com.cn/{code[2:]}/bonus.html",
                     headers={"Referer": "http://basic.10jqka.com.cn/"}, retries=4)
    t = r.content.decode("gbk", errors="ignore")
    rows = []
    for tr in re.findall(r'<tr class="J_pageritem[^"]*">(.*?)</tr>', t, flags=re.S):
        tds = [re.sub(r"<[^>]+>|\s+", "", x) for x in re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S)]
        if len(tds) < 9 or "实施" not in tds[8]:
            continue
        ex = pd.to_datetime(tds[6], errors="coerce")
        if pd.isna(ex):
            continue
        cash, q = parse_plan(tds[4])
        if cash > 0 or q > 0:
            rows.append({"ex_date": ex, "cash": cash, "q": q, "plan": tds[4]})
    pd.DataFrame(rows, columns=["ex_date", "cash", "q", "plan"]).to_parquet(out, index=False)


# ------------------------------------------------------------------ 重建

def true_returns(dates: pd.DatetimeIndex, R: np.ndarray, lim: np.ndarray, bonus: pd.DataFrame, H: np.ndarray | None = None):
    """返回 (真实日收益, 除权日标记, 异常日标记)。R 为不复权收盘（可有 NaN）。"""
    n = len(R)
    with np.errstate(all="ignore"):
        r = R / np.r_[np.nan, R[:-1]] - 1
    ev = np.zeros(n, dtype=bool)
    if not bonus.empty:
        for b in bonus.itertuples(index=False):
            i = int(dates.searchsorted(b.ex_date))
            if i <= 0 or i >= n or not (np.isfinite(R[i]) and np.isfinite(R[i - 1])):
                continue
            prev, c, q = R[i - 1], b.cash, b.q
            cands = []
            for ref in ((prev - c) / (1 + q), prev - c / (1 + q)):
                if ref > 0:
                    cands.append(R[i] / ref - 1)
            if not cands:
                continue
            ok = [x for x in cands if abs(x) <= lim[i] + 0.011]
            pick = min(ok or cands, key=abs)
            r[i] = pick
            ev[i] = True
    bad = ~ev & np.isfinite(r) & (np.abs(r) > lim + 0.02)
    if dates[0] > pd.Timestamp("2016-01-08"):        # 2016 年以后上市的新股：前 5 个交易日不设涨跌停
        bad[:6] = False
    # 异常日：源后复权的涨跌在合理范围内就用它（多为分红页没记录的配股等），否则保留不复权涨跌（如重整复牌不设涨跌停）
    if H is not None:
        with np.errstate(all="ignore"):
            hr = H / np.r_[np.nan, H[:-1]] - 1
        use_h = bad & (H > 0) & (np.r_[0, H[:-1]] > 0) & (np.abs(hr) <= lim + 0.02)
        r[use_h] = hr[use_h]
    r[~np.isfinite(r)] = 0.0
    r[0] = 0.0
    return r, ev, bad


def rebuild_one(g: pd.DataFrame, raw: pd.DataFrame | None, bonus: pd.DataFrame, lim1: float, chinext: bool):
    g = g.sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(g["date"])
    info = {"ok": raw is not None and not raw.empty, "events": 0, "bad": 0, "no_raw": 0}
    if not info["ok"]:
        return g, info
    rw = raw.drop_duplicates("date").set_index("date").reindex(dates)
    R = rw["close"].values.astype(float)
    R[~(R > 0)] = np.nan
    have = np.isfinite(R)
    info["no_raw"] = int((~have).sum())
    lim = np.full(len(dates), lim1)
    if chinext:
        lim[dates < CHINEXT_CHANGE] = 0.10
    H = g["close"].values
    r, ev, bad = true_returns(dates, R, lim, bonus, H)
    # 没有不复权数据的日子：用源后复权的涨跌（都为正时）
    with np.errstate(all="ignore"):
        hr = H / np.r_[np.nan, H[:-1]] - 1
    miss = ~(have & np.r_[False, have[:-1]])
    miss[0] = False
    r = np.where(miss & np.isfinite(hr) & (H > 0) & (np.r_[0, H[:-1]] > 0) & (np.abs(hr) <= lim + 0.02), hr,
                 np.where(miss, 0.0, r))
    info["events"], info["bad"] = int(ev.sum()), int(bad.sum())
    base = R[have][0] if have.any() else 1.0
    P = base * np.cumprod(1 + r)
    fac = pd.Series(np.where(have, P / np.where(have, R, 1.0), np.nan)).ffill().bfill().values
    out = g.copy()
    for c in ["open", "high", "low"]:
        x = rw[c].values.astype(float)
        okx = np.isfinite(x) & (x > 0) & have
        with np.errstate(all="ignore"):
            alt = np.where(H > 0, g[c].values / H * P, P)
        out[c] = np.where(okx, x * fac, alt)
    out["close"] = P
    info["p_last"] = float(P[-1])
    info["factor"] = float(P[-1] / R[-1]) if have[-1] else np.nan
    info["last_raw"] = float(R[-1]) if have[-1] else np.nan
    return out, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(store.ROOT / ".cache" / "fix"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dry", action="store_true", help="全部重建但不写回（先看统计）")
    args = ap.parse_args()
    cache = Path(args.cache)
    (cache / "raw").mkdir(parents=True, exist_ok=True)
    (cache / "bonus").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = store.load_daily("2016-01-01", real=False)
    codes = sorted(df["code"].unique())
    todo = SAMPLES if args.check else codes
    names = store.read_meta("universe").set_index("code")["name"]
    print(f"{len(df)} 行，{len(codes)} 只；下载 {len(todo)} 只的不复权日线和分红记录", flush=True)
    failed = set()
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {}
        for c in todo:
            futs[ex.submit(fetch_raw, c, cache)] = (c, "不复权")
            futs[ex.submit(fetch_bonus, c, cache)] = (c, "分红")
        for i, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except Exception as e:
                failed.add(futs[f][0])
                print("失败", futs[f], str(e)[:80], flush=True)
            if i % 500 == 0:
                print(f"{i}/{len(futs)}  {time.time() - t0:.0f}s", flush=True)
    if failed:
        print(f"下载失败 {len(failed)} 只，重跑本脚本会补下载；这些股票本次保持原样：", " ".join(sorted(failed)[:40]), flush=True)
    print(f"下载完成  {time.time() - t0:.0f}s", flush=True)

    outs, infos = [], {}
    for code, g in df.groupby("code", sort=False):
        if code not in todo:
            continue
        rp, bp = cache / "raw" / f"{code}.parquet", cache / "bonus" / f"{code}.parquet"
        if code in failed or not rp.exists() or not bp.exists():
            outs.append(g)
            infos[code] = {"ok": False}
            continue
        raw, bonus = pd.read_parquet(rp), pd.read_parquet(bp)
        if not raw.empty:
            raw["date"] = pd.to_datetime(raw["date"]).astype(g["date"].dtype)
        if not bonus.empty:
            bonus["ex_date"] = pd.to_datetime(bonus["ex_date"])
        # 涨跌停用"非 ST"的幅度判断异常（ST 状态会变，按现在的名字判断会把以前正常的涨跌当成异常）
        new, info = rebuild_one(g, raw, bonus, sources.limit_pct(code, ""), code[2:5] in ("300", "301", "302"))
        outs.append(new)
        infos[code] = info
    new = pd.concat(outs, ignore_index=True).sort_values(["code", "date"])
    for c in SAMPLES:
        if c in infos and infos[c].get("ok"):
            a = df[df["code"] == c].sort_values("date")
            b = new[new["code"] == c]
            print(f"{c} {names.get(c, '')}：除权日 {infos[c]['events']}，异常日 {infos[c]['bad']}，"
                  f"旧总收益 {a.close.iloc[-1] / a.close.iloc[0] - 1:+.1%} → 新 {b.close.iloc[-1] / b.close.iloc[0] - 1:+.1%}", flush=True)
    ok = [i for i in infos.values() if i.get("ok")]
    print(f"重建 {len(ok)} 只，除权日合计 {sum(i['events'] for i in ok)}，异常日合计 {sum(i['bad'] for i in ok)}，"
          f"保持原样 {len(infos) - len(ok)} 只", flush=True)
    worst = sorted(((i["bad"], c) for c, i in infos.items() if i.get("ok") and i["bad"]), reverse=True)[:15]
    print("异常日最多的股票：", worst)
    if args.check or args.dry:
        return 0

    cur = sources.now_bj().year
    new["date"] = pd.to_datetime(new["date"])
    for y, gy in new.groupby(new["date"].dt.year):
        if y < cur:
            store.save_year(gy, y)
        else:
            for d, gd in gy.groupby("date"):
                store.save_day(gd, d)
    fac = store.read_meta("factors").set_index("code")
    for c, i in infos.items():
        if not i.get("ok") or c not in fac.index:
            continue
        if np.isfinite(i.get("factor", np.nan)):
            fac.at[c, "factor"] = i["factor"]
            fac.at[c, "raw_close"] = i["last_raw"]
        elif fac.at[c, "raw_close"] > 0:
            fac.at[c, "factor"] = i["p_last"] / fac.at[c, "raw_close"]
    store.write_meta("factors", fac.reset_index())
    print(f"已写回 data/daily 和 factors。用时 {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
