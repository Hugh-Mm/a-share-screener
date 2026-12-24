"""手机提醒的测试，不联网。运行：python scripts/test_notify.py"""
import datetime as dt
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import notify  # noqa: E402

os.environ["GITHUB_REPOSITORY"] = "someone/repo"
T = lambda s: dt.datetime.fromisoformat(s)  # noqa: E731


def book(sell=(), buy=(), pos=()):
    return {"positions": [{"code": c, "name": n, "shares": s} for c, n, s in pos], "pending_sells": [{"code": c, "reason": r} for c, r in sell],
            "pending_buys": [{"code": c, "name": n, "signal_px": p, "backup": b} for c, n, p, b in buy]}


busy = {"decided": "2026-12-23", "books": {
    "S.MX.JS": book(sell=[("sh600016", "止盈")], buy=[("sh600048", "保利发展", 5.5, False)], pos=[("sh600016", "民生银行", 600)]),
    "S.MX.DL": book(buy=[("sz000949", "新乡化纤", 4.76, True)]), "S.MX.AN": book()}}
idle = {"decided": "2026-12-23", "books": {f"S.MX.{k}": book() for k in ("JS", "DL", "AN")}}

tag, body = notify.plan(busy, T("2026-12-23T15:20"), None)
assert tag == "list:2026-12-23" and "民生银行" in body and "600 股" in body and "保利发展" in body and "新乡化纤" not in body
assert body.index("卖出") < body.index("买入 ")
assert notify.plan(idle, T("2026-12-23T15:20"), None) is None                                  # 没事不发
assert notify.plan(busy, T("2026-12-24T10:40"), "2026-12-24") is None                          # 盘中不重复发昨天的
assert notify.plan(busy, T("2026-12-24T16:40"), "2026-12-24")[0] == "stale:2026-12-24"          # 交易日没更新
assert notify.plan(busy, T("2027-01-01T16:40"), "2026-12-31") is None                          # 节假日不误报
assert notify.plan(busy, T("2026-12-24T16:40"), None) is None                                  # 行情日期取不到就不下结论
assert notify.plan(busy, T("2026-12-24T00:30"), "2026-12-23") == (tag, body)                   # 半夜才补上结算：照发，编号和白天发的一样，不会重复
assert notify.plan(busy, T("2026-12-24T09:20"), "2026-12-24") is None                          # 已经是新的一天了，不再发昨天的
assert notify.plan(idle, T("2026-12-24T00:30"), "2026-12-23") is None

calls, store = [], {"issues": [], "comments": []}


def fake(path, data=None):
    calls.append((path, data))
    if data is None:
        return store["issues"] if path.startswith("/issues?") else store["comments"]
    if path == "/issues":
        x = {"title": data["title"], "number": 7, "comments": 0}
        store["issues"].append(x)
        return x
    store["comments"].append({"body": data["body"], "user": {"login": notify.BOT}})
    store["issues"][0]["comments"] += 1
    return {}


notify.api = fake
notify.send(tag, body)
notify.send(tag, body)                                                                         # 第二次不再发
assert len(store["comments"]) == 1 and store["comments"][0]["body"].startswith("@someone ")
store["comments"][0]["user"]["login"] = "stranger"                                              # 别人写的编号不算
notify.send(tag, body)
assert len(store["comments"]) == 2
print("提醒测试通过")
