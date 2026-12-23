"""行情缺股票时重试、同一天重复保存不丢股票的测试（不联网）。
    python scripts/test_quotes.py
"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from screener import sources, store  # noqa: E402

codes = [f"sh60{i:04d}" for i in range(300)]
calls = []


def fake(url, **_):
    want = url.split("q=")[1].split(",")
    calls.append(len(want))
    n = len(calls)
    f = lambda c: f'v_{c}="' + "~".join(["1", "名", c[2:], "10", "9.9", "9.95"] + ["0"] * 24 + ["20261223150000"] + ["0", "0", "10.1", "9.8", "0", "100", "10"] + ["0"] * 9 + ["10.9", "8.9"] + ["0"] * 30) + '"'  # noqa: E731
    drop = {codes[7]} | (set(want) if n == 2 else set(want[:30]) if n == 4 else set())             # 第 2 批整批不返回、第 4 批缺一半；有一只一直没有
    return SimpleNamespace(content=";".join(f(c) for c in want if c not in drop).encode("gbk"))


sources._get, sources.time = fake, SimpleNamespace(sleep=lambda s: None)
q = sources.quotes(codes)
assert len(q) == 299 and q["code"].is_unique and codes[7] not in set(q["code"]), len(q)

with tempfile.TemporaryDirectory() as tmp:
    store.DAILY = Path(tmp)
    day = pd.Timestamp("2026-12-23")
    bar = lambda cs, px: pd.DataFrame({"date": day, "code": cs, "open": px, "high": px, "low": px, "close": px, "volume": 1.0})  # noqa: E731
    store.save_day(bar(codes, 10.0), day)
    d = pd.read_parquet(store.save_day(bar(codes[:200], 11.0), day)).set_index("code")["close"]
    assert len(d) == 300 and (d[codes[:200]] == 11).all() and (d[codes[200:]] == 10).all()
print("行情和保存测试通过")
