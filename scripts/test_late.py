"""晚到的定时：什么时候补结算、什么时候跳过。不联网。运行：python scripts/test_late.py"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run  # noqa: E402

T = dt.datetime.fromisoformat
asked = []


def quotes(day):
    def f(codes):
        asked.append(codes)
        return pd.DataFrame({"code": codes, "dt": [pd.Timestamp(day + " 16:14")]})
    return f


def late(now, last_trade, decided):
    run.sources.quotes = quotes(last_trade)
    return run.overdue(T(now), decided)


# 2026-12-24 是周四，12-25 周五；2027-01-01 周五休市
assert late("2026-12-24T22:37", "2026-12-24", "2026-12-24") is None                  # 已经结算过：跳过
assert late("2026-12-24T22:37", "2026-12-24", "2026-12-23") == "2026-12-24"          # 当天没结算：晚上补
assert late("2026-12-25T00:30", "2026-12-24", "2026-12-23") == "2026-12-24"          # 过了半夜也补
assert late("2026-12-26T10:00", "2026-12-25", "2026-12-24") == "2026-12-25"          # 周五没结算：周末补
assert late("2026-12-28T06:00", "2026-12-25", "2026-12-24") == "2026-12-25"          # 周一一早还来得及
assert late("2026-12-28T06:00", "2026-12-25", "2026-12-25") is None
assert late("2027-01-01T20:00", "2026-12-31", "2026-12-31") is None                  # 元旦：没有新的一天，不会重复结算
assert late("2026-12-24T22:37", "2026-12-24", "") == "2026-12-24"                    # 从没结算过
n = len(asked)
assert late("2026-12-25T08:45", "2026-12-24", "2026-12-23") is None and len(asked) == n      # 快开盘了：不补，也不去问行情
assert late("2026-12-25T09:10", "2026-12-25", "2026-12-23") is None and len(asked) == n


def fail(codes):
    raise RuntimeError("断网")


run.sources.quotes = fail
assert run.overdue(T("2026-12-24T22:37"), "2026-12-23") is None                      # 取不到行情：这次不动，等下一次
run.sources.quotes = lambda codes: pd.DataFrame()
assert run.overdue(T("2026-12-24T22:37"), "2026-12-23") is None
print("晚到的定时测试通过")
