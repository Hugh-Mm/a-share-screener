"""下载历史日线（后复权），写入 data/。**只用来补新上市的股票，或从零重建。**

注意：这里取的后复权价对分红用加法，和仓库里的标准乘法复权不是同一个数。已有的股票补几天要用 screener/repair.py；
从零重建之后必须接着跑 scripts/fix_adjust.py。

用法：
    python scripts/backfill.py                  # 全市场，从 2016-01-01 开始
    python scripts/backfill.py --codes sh600519 sz000001   # 只补这几只（新股或缺失的）
中断后重跑会从缓存继续（缓存目录 --cache，默认 .cache/backfill）。

数据源：同花顺后复权全历史（每只 1 次请求），失败时用腾讯。两者数值一致。
复权因子 = 后复权收盘 / 不复权收盘，不复权收盘取自腾讯实时行情（一次批量请求）。
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from screener import sources, store  # noqa: E402


def last_complete_day() -> pd.Timestamp:
    now = sources.now_bj()
    today = pd.Timestamp(now.date())
    return today if (now.hour, now.minute) >= (15, 5) else today - pd.Timedelta(days=1)


def fetch_one(code: str, start: str, cutoff: pd.Timestamp, cache: Path,
              use_tencent: bool = True) -> tuple[str, int]:
    out = cache / f"{code}.parquet"
    if out.exists():
        return code, -1
    try:
        h = sources.ths_hfq_history(code, start=start)
    except Exception:
        if not use_tencent:
            raise
        h = sources.hfq_history(code, start=start, end=cutoff.date().isoformat())
    if h.empty:
        pd.DataFrame(columns=store.COLS).to_parquet(out)
        return code, 0
    h = h[h["date"] <= cutoff].copy()
    h["code"] = code
    h[store.COLS].to_parquet(out, index=False)
    return code, len(h)


def compute_factors(last_bars: pd.DataFrame) -> pd.DataFrame:
    """last_bars: 每只股票最后一根已收盘的后复权K线（code, date, close）。"""
    q = sources.quotes(last_bars["code"].tolist()).set_index("code")
    lb = last_bars.set_index("code")
    q = q.reindex(lb.index)
    qdate = q["dt"].dt.normalize()
    # 行情日期就是最后一根K线的日期（已收盘）→ 用现价；行情日期更晚（今天在交易）→ 用昨收
    raw_close = q["price"].where(qdate == lb["date"], q["prev_close"])
    fac = pd.DataFrame({"code": lb.index, "factor": (lb["close"] / raw_close).values,
                        "raw_close": raw_close.values, "last_date": lb["date"].values})
    return fac.dropna()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--codes", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-tencent", action="store_true", help="同花顺失败时不改用腾讯")
    ap.add_argument("--cache", default=str(store.ROOT / ".cache" / "backfill"))
    args = ap.parse_args()

    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    cutoff = last_complete_day()

    if args.codes:
        codes = [sources.norm_code(c) for c in args.codes]
        have = set(store.read_meta("factors").get("code", []))
        if have & set(codes):
            print(f"跳过已有的 {len(have & set(codes))} 只：复权算法不同，接上去会跳价，请用 screener/repair.py")
            codes = [c for c in codes if c not in have]
        if not codes:
            return
    else:
        uni = sources.universe()
        store.write_meta("universe", uni)
        codes = uni["code"].tolist()
    print(f"{len(codes)} 只股票，截止 {cutoff.date()}", flush=True)

    t0 = time.time()
    done = 0
    failed = []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch_one, c, args.start, cutoff, cache, not args.no_tencent): c for c in codes}
        for f in as_completed(futs):
            done += 1
            try:
                f.result()
            except Exception as e:  # 单只失败不影响整体，重跑会补
                failed.append(futs[f])
                print("失败", futs[f], e, flush=True)
            if done % 200 == 0:
                print(f"{done}/{len(codes)}  {time.time() - t0:.0f}s", flush=True)

    parts = [pd.read_parquet(cache / f"{c}.parquet") for c in codes if (cache / f"{c}.parquet").exists()]
    parts = [p for p in parts if not p.empty]
    if not parts:
        print("没有数据")
        return
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    last = df.sort_values("date").groupby("code").tail(1)[["code", "date", "close"]]
    fac = compute_factors(last)

    old_fac = store.read_meta("factors")
    if args.codes and not old_fac.empty:
        fac = pd.concat([old_fac[~old_fac["code"].isin(fac["code"])], fac])
    store.write_meta("factors", fac)

    cur_year = cutoff.year
    for y, g in df.groupby(df["date"].dt.year):
        if y < cur_year:
            yf = store.DAILY / f"{y}.parquet"
            if args.codes and yf.exists():
                g = pd.concat([pd.read_parquet(yf), g[store.COLS]]).drop_duplicates(["code", "date"], keep="last")
            store.save_year(g, y)
        else:
            for d, gd in g.groupby("date"):
                p = store.DAILY / f"{d.year}" / f"{d:%Y%m%d}.parquet"
                if args.codes and p.exists():
                    gd = pd.concat([pd.read_parquet(p), gd[store.COLS]]).drop_duplicates(["code", "date"], keep="last")
                store.save_day(gd, d)

    if not args.codes:
        idx = sources.index_history(args.start)
        store.write_meta("index", idx[idx["date"] <= cutoff])
        ind = sources.sw1_industries()
        if not ind.empty:
            ind["updated"] = pd.Timestamp(sources.now_bj().date())
            store.write_meta("industry", ind)
    print(f"完成：{len(df)} 行，{df['code'].nunique()} 只，失败 {len(failed)} 只，用时 {time.time() - t0:.0f}s",
          flush=True)
    if failed:
        print("失败列表：", " ".join(failed))


if __name__ == "__main__":
    main()
