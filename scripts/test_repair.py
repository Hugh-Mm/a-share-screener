"""补漏日线的测试（不联网）：普通、当天除权、下一天除权、连缺两天、停牌、收盘价定不下来、大面积失败不写。
    python scripts/test_repair.py
"""
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from screener import repair, store  # noqa: E402

T = pd.Timestamp
D0, D1, D2, D3 = (T(f"2026-12-{x}") for x in (21, 22, 23, 24))           # D0 已存，D1、D2 缺，D3 = 今天
snap = {
    # 日期: (收盘前快照价, 除权参考价, 成交量)。真实收盘：D1 = 下一天的参考价
    "sh600001": {D1: (10.21, 10.00, 100.), D2: (10.52, 10.20, 100.)},       # 普通：10 → 10.20 → 10.50
    "sh600002": {D1: (19.41, 19.50, 100.), D2: (19.61, 19.40, 100.)},       # D1 除权（20 → 参考价 19.50）→ 19.40 → 19.60
    "sh600003": {D1: (30.0, 30.0, 100.), D2: (31.01, 30.0, 100.)},          # 今天除权：今天行情的昨收是 28.0，和 31.01 差太多，要问同花顺
    "sh600004": {},                                                          # 停牌
    "sh600005": {D1: (5.0, 5.0, 100.), D2: (5.5, 5.0, 100.)},               # 今天除权，同花顺也取不到：不补
    "sh600006": {D1: (10.0, 10.0, 100.), D2: (10.0, 10.0, 100.)},           # 今天分红 1%，同花顺取不到：也不能补（以前会把这 1% 丢掉）
}
yclose = pd.Series({"sh600001": 10.50, "sh600002": 19.60, "sh600003": 28.0, "sh600004": 8.0, "sh600005": 4.0, "sh600006": 9.9})
raw0 = {"sh600001": 10.0, "sh600002": 20.0, "sh600003": 30.0, "sh600004": 8.0, "sh600005": 5.0, "sh600006": 10.0}
repair.snapshot = lambda c, n: pd.DataFrame.from_dict(snap[c], orient="index", columns=["px", "ref", "vol"]).pipe(lambda x: x.set_axis(pd.DatetimeIndex(x.index)))
kline = pd.DataFrame({"open": [29.9, 30.1], "high": [30.2, 31.3], "low": [29.8, 30.0], "close": [30.0, 31.0], "volume": [111., 222.]}, index=[D1, D2])
repair.WAIT = 0
repair.exact = lambda c: kline if c == "sh600003" else None

with tempfile.TemporaryDirectory() as tmp:
    store.DAILY, store.META = Path(tmp) / "daily", Path(tmp) / "meta"
    fac0 = pd.DataFrame({"code": list(raw0), "factor": 2.0, "raw_close": list(raw0.values()), "last_date": D0})
    store.write_meta("factors", fac0)
    fac, bad = repair.fill([D1, D2], D3, yclose)
    f = fac.set_index("code")
    assert bad == ["sh600005", "sh600006"], bad
    a, b = (pd.read_parquet(store.DAILY / "2026" / f"202612{x}.parquet").set_index("code") for x in (22, 23))
    assert set(a.index) == set(b.index) == {"sh600001", "sh600002", "sh600003"}
    ok = lambda x, y: abs(x / y - 1) < 1e-9  # noqa: E731
    assert ok(a.close["sh600001"], 20.4) and ok(b.close["sh600001"], 21.0) and ok(f.factor["sh600001"], 2.0) and f.raw_close["sh600001"] == 10.5
    # 除权：涨跌按参考价算，因子变成 2 × 20 / 19.5
    assert ok(f.factor["sh600002"], 2 * 20 / 19.5) and ok(a.close["sh600002"], 40 * 19.4 / 19.5) and ok(b.close["sh600002"], 40 * 19.4 / 19.5 * 19.6 / 19.4)
    # 今天除权：昨天的收盘价用同花顺的 31，不是今天的参考价 28；开高低是真实的
    assert ok(b.close["sh600003"], 62.0) and ok(b.high["sh600003"], 62.6) and f.raw_close["sh600003"] == 31.0 and b.volume["sh600003"] == 222
    assert f.last_date["sh600004"] == D0 and f.last_date["sh600005"] == D0 and f.last_date["sh600001"] == D2
    # 大面积失败：报错，什么都不写
    store.write_meta("factors", fac0)
    before = {p: p.read_bytes() for p in Path(tmp).rglob("*.parquet")}
    repair.snapshot = lambda c, n: (_ for _ in ()).throw(RuntimeError("连不上"))
    try:
        repair.fill([D1, D2], D3, yclose)
        raise SystemExit("应该报错")
    except RuntimeError as e:
        assert "这次不写" in str(e)
    assert before == {p: p.read_bytes() for p in Path(tmp).rglob("*.parquet")}
print("补漏日线测试通过")
