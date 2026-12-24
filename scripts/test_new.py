"""新做法（防火门、机器选股、ETF 价格）的测试。运行：python scripts/test_new.py"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from screener import machine, store, tape, valuation  # noqa: E402

TMP = Path(tempfile.mkdtemp())


def quote(codes, px, prev=None):
    return pd.DataFrame({"open": px, "price": [p * 1.01 for p in px], "high": [p * 1.02 for p in px], "volume": 1e5, "limit_up": [p * 1.1 for p in px], "limit_down": [p * 0.9 for p in px], "prev_close": prev or px}, index=codes)


def test_tape():
    tape.DIR = TMP / "tape"
    days = pd.DatetimeIndex(["2026-12-23", "2026-12-24", "2026-12-25"])
    lists, an = {"jingshui": ["sh600001"], "duli": []}, {"anchor": ["sh600002"], "simple": ["sh600003", "sh600004"]}
    qi, etf = quote(["sh600001", "sh600002", "sh600003", "sh600004", "sh600009"], [10, 11, 12, 13, 14.0]), quote(["sh518880"], [7.5])
    fac, names = pd.Series(1.0, index=[*qi.index, "sh518880"]), {"sh600009": "九", "sh518880": "黄金ETF"}
    # 新做法没算出来（extra 是空的）：原来的照常记
    assert tape.append("2026-12-23", lists, an, pd.concat([qi, pd.DataFrame()]), fac, names, days, 4000.0, {})
    x = json.loads((tape.DIR / "2026-12.json").read_text(encoding="utf-8"))["days"][-1]
    assert set(x["sig"]) == {"JS", "DL", "A", "B", "C", "AN", "SP"} and len(x["px"]) == 4
    # 后来算出来了：补进去，原有的不动；再补一次什么都不做；日期不对不补
    before = json.dumps({k: x["sig"][k] for k in ("JS", "AN", "SP")}), dict(x["px"])
    extra = {"FD": ["sh600003"], "ML": ["sh600009"], "ETF": ["sh518880"]}
    both = pd.concat([qi, etf])
    assert tape.fill("2026-12-23", extra, both, fac, names) == ["FD", "ML", "ETF"]
    assert tape.fill("2026-12-23", {**extra, "ML": ["sh600001"]}, both, fac, names) == [] and tape.fill("2026-12-24", extra, both, fac, names) == []
    b = json.loads((tape.DIR / "2026-12.json").read_text(encoding="utf-8"))
    y = b["days"][-1]
    assert json.dumps({k: y["sig"][k] for k in ("JS", "AN", "SP")}) == before[0] and all(y["px"][c] == v for c, v in before[1].items())
    assert y["sig"]["ML"] == ["sh600009"] and y["px"]["sh518880"] == [7.5, 7.575] and b["names"]["sh518880"] == "黄金ETF" and b["fac"]["sh600009"] == [["2026-12-23", 1.0]]
    assert tape.last_factor("sh518880") == ("2026-12-23", 1.0, 7.575) and tape.last_factor("sh999999") == (None, 1.0, None)
    # 防火门关着：名单是"清仓"，不当成股票代码去取价格；昨天名单里的 ETF 接着记价格
    assert tape.append("2026-12-24", lists, an, both, fac, names, days, 4010.0, {"FD": [machine.CASH], "ML": [machine.CASH]})
    z = json.loads((tape.DIR / "2026-12.json").read_text(encoding="utf-8"))["days"][-1]
    assert z["sig"]["FD"] == ["清仓"] and "清仓" not in z["px"] and "sh518880" in z["px"] and z["i"] == y["i"] + 1


def test_door():
    valuation.FILE, valuation.DOOR = TMP / "pb.csv", TMP / "door.json"
    pd.DataFrame({"month": [f"2025-{m:02d}" for m in range(1, 13)], "pb": [2.0] * 11 + [3.0]}).to_csv(valuation.FILE, index=False)
    day = pd.Timestamp("2026-01-15")
    assert valuation.state(day, True)["shut"] and not valuation.state(day, False)["shut"]                 # 又贵又弱才关
    valuation.update(day, 9.0)
    s = valuation.state(day, True)
    assert s["month"] == "2025-12" and s["pb"] == 3.0                                                     # 这个月还没过完，不用
    valuation.update(day, float("nan"))                                                                  # 算不出来就不动
    assert valuation.history()["2026-01"] == 9.0 and valuation.state(pd.Timestamp("2026-02-02"), True)["pb"] == 9.0
    pd.DataFrame({"month": ["2025-01", "2025-02", "2025-03"], "pb": [3.0, 3.0, 2.0]}).to_csv(valuation.FILE, index=False)
    assert not valuation.state(pd.Timestamp("2025-04-10"), True)["shut"]                                  # 便宜的时候再弱也不关
    # 只在简单做法的调仓日看一次门
    assert valuation.door("2026-12-22", False)["shut"] is False and valuation.door("2026-12-22", True)["shut"] is False
    assert valuation.door("2027-01-15", True, save=False)["shut"] is True and valuation.door("2026-12-22", True)["shut"] is False      # 盘中只看不存
    assert valuation.door("2027-01-15", True)["shut"] is True and valuation.door("2027-01-15", False)["shut"] is True


def test_machine():
    text = "tree\nversion=v4\n\nTree=0\nnum_leaves=3\nnum_cat=0\nsplit_feature=1 0\nthreshold=0.25 -0.1\nleft_child=1 -1\nright_child=-2 -3\nleaf_value=1 2 4\n\n\nTree=1\nnum_leaves=1\nnum_cat=0\nleaf_value=0.5\n\n\nend of trees\n"
    got = machine.Trees(text).predict(np.array([[-0.2, 0.0], [0.0, 0.25], [0.0, 0.3]]))
    assert got.tolist() == [1.5, 4.5, 2.5], got                                                          # 小于等于走左边
    name = "pick_20261224"
    J = json.loads((machine.MODELS / f"{name}.json").read_text(encoding="utf-8"))
    assert J["features"] == list(machine.FEAT), "模型用的指标和程序里的不一样"
    rng = np.random.default_rng(0)
    f = pd.DataFrame(rng.random((500, len(J["features"]))) - .5, columns=J["features"], index=[f"c{i}" for i in range(500)]).astype("float16")
    s = machine.score(f, name)
    assert s.is_monotonic_decreasing and len(s) == 500 and 0 < s.min() and s.max() <= 2
    assert np.allclose(machine.score(f[J["features"][::-1]], name), s)                                   # 列的顺序不影响
    b = machine.Trees((machine.MODELS / f"{name}.txt").read_text(encoding="utf-8")).predict(f.iloc[:3].astype("float32").values)
    assert np.allclose(b, EXPECT, atol=1e-9), b.tolist()                                                 # 和 lightgbm 4.7 算的一样
    # 调仓日才换；股票池明显不全时不换；门关着时名单是"清仓"
    machine.STATE = TMP / "machine.json"
    cfg = {"machine": {"model": name, "list": 60, "rebalance_weekday": 4, "every_weeks": 4, "max_gap_days": 31}, "simple": {}}
    st = {"last_rebalance": "2026-12-24", "list": ["a", "b"], "shut": False}
    assert machine.update(st, pd.Timestamp("2027-01-15"), [], None, None, None, cfg, True) is st
    assert machine.update(st, pd.Timestamp("2027-01-22"), ["x"] * 10, None, None, None, cfg, True) is st and not machine.STATE.exists()
    assert machine.next_date(st, cfg) == "2027-01-22"
    assert machine.signal(st) == ["a", "b"] and machine.signal({**st, "shut": True}) == ["清仓"]


EXPECT = json.loads(Path(__file__).with_name("test_new.json").read_text())

if __name__ == "__main__":
    test_tape()
    test_door()
    test_machine()
    print("新做法测试通过")
