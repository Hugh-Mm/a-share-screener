"""下载基本面数据到 data/fundamentals/（每周运行一次）。

    python scripts/fetch_fundamentals.py                 # 全市场
    python scripts/fetch_fundamentals.py --codes sh600519
    python scripts/fetch_fundamentals.py --unlock-start 2015-01-01   # 首次：解禁日历含历史

文件（只在内容有变化时才重写，减少仓库增长）：
  fin_q.parquet     code, period, dedt_q, np_q, rev_q, goodwill, equity（单季度利润 + 期末资产负债）
  holders.parquet   code, date, holders（股东户数）
  pledge.parquet    code, pledge（持股≥5%的十大股东中最高的质押比例，0~1）, updated
  forecast.parquet  code, ann_date, period, np_low, np_high, text（业绩预告）
  unlock.parquet    code, date, shares, mv, ann_date（限售解禁）
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from screener import fundamentals as F  # noqa: E402
from screener import sources, store  # noqa: E402

OUT = store.DATA / "fundamentals"
MIN_PERIOD = pd.Timestamp("2013-12-31")


def fetch_one(code: str, cache: Path) -> str:
    p = cache / f"{code}.pkl"
    if p.exists():
        return code
    inc = F.ths_income(code)
    bal = F.ths_balance(code)
    hold, pledge, _ = F.ths_holder(code)
    try:
        fc = F.ths_forecast(code)
    except Exception:
        fc = pd.DataFrame(columns=["ann_date", "period", "np_low", "np_high", "text"])
    with open(p, "wb") as fh:
        pickle.dump({"inc": inc, "bal": bal, "hold": hold, "pledge": pledge, "fc": fc}, fh)
    return code


def save_if_changed(df: pd.DataFrame, name: str, keys: list[str]) -> bool:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.parquet"
    df = df.sort_values(keys).reset_index(drop=True)
    if path.exists():
        old = pd.read_parquet(path)
        try:
            if old.shape == df.shape and old.astype(str).equals(df.astype(str)):
                return False
        except Exception:
            pass
    df.to_parquet(path, index=False, compression="zstd")
    return True


def merge_codes(new: pd.DataFrame, name: str, codes: list[str]) -> pd.DataFrame:
    """--codes 模式：只替换这些股票的行。"""
    path = OUT / f"{name}.parquet"
    if not path.exists():
        return new
    old = pd.read_parquet(path)
    return pd.concat([old[~old["code"].isin(codes)], new], ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", nargs="*")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--cache", default=str(ROOT / ".cache" / "fund"))
    ap.add_argument("--unlock-start", help="解禁日历从哪天开始取（默认：已有数据则只刷新近期）")
    ap.add_argument("--skip-unlock", action="store_true")
    args = ap.parse_args()

    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    codes = [sources.norm_code(c) for c in args.codes] if args.codes else store.read_meta("universe")["code"].tolist()
    t0 = time.time()
    failed = []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch_one, c, cache): c for c in codes}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except Exception as e:
                failed.append(futs[f])
                print("失败", futs[f], str(e)[:100], flush=True)
            if i % 200 == 0:
                print(f"{i}/{len(codes)}  {time.time() - t0:.0f}s", flush=True)

    fin, hold, pl, fc = [], [], [], []
    today = pd.Timestamp(sources.now_bj().date())
    for c in codes:
        p = cache / f"{c}.pkl"
        if not p.exists():
            continue
        d = pickle.load(open(p, "rb"))
        m = d["inc"].merge(d["bal"], on="period", how="outer")
        m["code"] = c
        fin.append(m[m["period"] >= MIN_PERIOD])
        if not d["hold"].empty:
            h = d["hold"].copy()
            h["code"] = c
            hold.append(h)
        pl.append({"code": c, "pledge": d["pledge"], "updated": today})
        if not d["fc"].empty:
            x = d["fc"].copy()
            x["code"] = c
            fc.append(x)

    changed = []
    if fin:
        df = pd.concat(fin, ignore_index=True)[["code", "period", "dedt_q", "np_q", "rev_q", "goodwill", "equity"]]
        if args.codes:
            df = merge_codes(df, "fin_q", codes)
        changed.append(("fin_q", save_if_changed(df, "fin_q", ["code", "period"])))
    if hold:
        df = pd.concat(hold, ignore_index=True)[["code", "date", "holders"]]
        if args.codes:
            df = merge_codes(df, "holders", codes)
        changed.append(("holders", save_if_changed(df, "holders", ["code", "date"])))
    if pl:
        df = pd.DataFrame(pl)
        if args.codes:
            df = merge_codes(df, "pledge", codes)
        old = OUT / "pledge.parquet"
        # 质押比例没变就不重写（updated 日期不算变化）
        if old.exists():
            o = pd.read_parquet(old)
            if o[["code", "pledge"]].sort_values("code").reset_index(drop=True).astype(str).equals(
                    df[["code", "pledge"]].sort_values("code").reset_index(drop=True).astype(str)):
                df = None
        changed.append(("pledge", save_if_changed(df, "pledge", ["code"]) if df is not None else False))
    if fc:
        df = pd.concat(fc, ignore_index=True)[["code", "ann_date", "period", "np_low", "np_high", "text"]]
        if args.codes:
            df = merge_codes(df, "forecast", codes)
        changed.append(("forecast", save_if_changed(df, "forecast", ["code", "ann_date", "period"])))

    if not args.skip_unlock and not args.codes:
        path = OUT / "unlock.parquet"
        start = args.unlock_start or ((today - pd.Timedelta(days=60)).date().isoformat() if path.exists()
                                      else "2015-01-01")
        end = (today + pd.Timedelta(days=400)).date().isoformat()
        try:
            u = F.sina_unlocks(start, end)
            if path.exists():
                old = pd.read_parquet(path)
                old = old[old["date"] < pd.Timestamp(start)]
                u = pd.concat([old, u], ignore_index=True).drop_duplicates(["code", "date", "shares"])
            changed.append(("unlock", save_if_changed(u, "unlock", ["code", "date", "shares"])))
        except Exception as e:
            print("解禁日历失败：", e)

    print(f"完成，用时 {time.time() - t0:.0f}s，失败 {len(failed)} 只；变化：{changed}")
    if failed:
        print("失败列表：", " ".join(failed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
