"""每日记录（screener/tape.py）的测试：历史窗口每天滚动时，交易日序号仍然每天加 1，中间漏记的天也算进去。
    python scripts/test_tape.py
"""
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from screener import tape  # noqa: E402

days = pd.bdate_range("2026-01-05", "2027-03-31")
qi = pd.DataFrame({"open": [10.0], "price": [10.1], "high": [10.2], "volume": [1.0], "limit_up": [11.0], "limit_down": [9.0]}, index=["sh600000"])
with tempfile.TemporaryDirectory() as tmp:
    tape.DIR = Path(tmp)
    use = [d for i, d in enumerate(days[200:270]) if i not in (7, 8, 30)]                # 漏记三天
    for d in use:
        win = days[(days <= d) & (days > d - pd.Timedelta(days=200))]                   # 滚动窗口
        assert tape.append(f"{d:%Y-%m-%d}", {"jingshui": ["sh600000"]}, {}, qi, pd.Series({"sh600000": 1.0}), {"sh600000": "测试"}, win, 100.0)
        assert not tape.append(f"{d:%Y-%m-%d}", {}, {}, qi, pd.Series(dtype=float), {}, win, 100.0)
    rec = [x for f in sorted(Path(tmp).glob("*.json")) for x in json.loads(f.read_text(encoding="utf-8"))["days"]]
    pos = {f"{d:%Y-%m-%d}": i for i, d in enumerate(days)}
    assert len(rec) == len(use) and all(x["i"] - rec[0]["i"] == pos[x["d"]] - pos[rec[0]["d"]] for x in rec)
print("每日记录测试通过")
