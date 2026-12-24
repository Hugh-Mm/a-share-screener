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

# 股票列表：某一页偶尔是空的 → 重取；一直是空的 → 报错，不拿残缺的列表用
import json  # noqa: E402

allc, hits = [f"sz{i:06d}" for i in range(1, 251)], {}


def fake_list(bad):
    def g(url, **_):
        if "StockCount" in url:
            return SimpleNamespace(text='"250"')
        p = int(url.split("page=")[1].split("&")[0])
        hits[p] = hits.get(p, 0) + 1
        return SimpleNamespace(text=json.dumps([] if p == 2 and hits[p] <= bad else [{"symbol": c, "name": c} for c in allc[(p - 1) * 100: p * 100]]))
    return g


sources._get = fake_list(2)
assert len(sources.universe()) == 250 and hits[2] == 3
hits.clear()
sources._get = fake_list(99)
try:
    sources.universe()
    raise SystemExit("漏页没有报错")
except RuntimeError as e:
    assert "第 2/3 页" in str(e)
old, new = pd.DataFrame({"code": allc, "name": "旧"}), pd.DataFrame({"code": allc[:100] + allc[200:] + ["sz301999"], "name": "新"})
m = sources.merge_universe(old, new, allc[:199])                # allc[199] 没有行情（退市）：可以去掉
assert len(m) == 250 and allc[199] not in set(m.code) and set(allc[100:199]) <= set(m.code) and "sz301999" in set(m.code)
assert (m.set_index("code").name[allc[:100]] == "新").all()

with tempfile.TemporaryDirectory() as tmp:
    store.DAILY = Path(tmp)
    day = pd.Timestamp("2026-12-23")
    bar = lambda cs, px: pd.DataFrame({"date": day, "code": cs, "open": px, "high": px, "low": px, "close": px, "volume": 1.0})  # noqa: E731
    store.save_day(bar(codes, 10.0), day)
    d = pd.read_parquet(store.save_day(bar(codes[:200], 11.0), day)).set_index("code")["close"]
    assert len(d) == 300 and (d[codes[:200]] == 11).all() and (d[codes[200:]] == 10).all()
print("行情和保存测试通过")
