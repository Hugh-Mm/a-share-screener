"""每日检查（check_daily.py）的判断，不联网。运行：python scripts/test_check.py"""
from __future__ import annotations

import copy
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_daily as C  # noqa: E402

T = dt.datetime.fromisoformat
DAYS = ["2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24"]


def run(t, event="workflow_dispatch", conclusion="success", status="completed"):
    return {"id": 1, "event": event, "status": status, "conclusion": conclusion, "t": T(t)}


BASE = {
    "now": T("2026-12-24T15:21"), "days": DAYS,
    "paper": {"settled": "2026-12-24", "decided": "2026-12-24", "combos": {"MX": {"nav": [["2026-12-23", 100.0, 3929.45], ["2026-12-24", 99.6, 3929.5]]}},
              "books": {"S.MX.JS": {"pending_sells": [], "pending_buys": [{"backup": True}]}, "S.JS": {"pending_sells": [1], "pending_buys": []}}},
    "web": {"date": "2026-12-24", "mode": "close", "freeze": {"ok": True, "until": "2027-06-22", "changed": []}},
    "tape": {"d": "2026-12-24", "sig": {"FD": ["清仓"], "ML": ["a"], "ETF": ["sh511010"]}, "px": {"sh511010": [1]}},
    "pick": [run("2026-12-24T15:01"), run("2026-12-23T15:43", "schedule")], "note": [run("2026-12-24T15:03", "workflow_run")], "fund": [run("2026-12-24T09:28")]}


def go(**kw):
    """改几处再判断，返回（带 ⚠ 的行，要补做的事，全部文字）。键里的点表示往下一层。"""
    f = copy.deepcopy(BASE)
    for k, v in kw.items():
        *up, last = k.split("__")
        x = f
        for u in up:
            x = x[u]
        x[last] = v
    out, need = C.judge(f)
    return [s for ok, s in out if not ok], need, "\n".join(s for _, s in out)


bad, need, text = go()
assert bad == [] and need == set() and "12-24 15:01 补跑" in text and "没有要买卖的" in text, text           # 备选的单子不算
assert "买卖 1 笔" in go(paper__books={"S.MX.AN": {"pending_sells": [1], "pending_buys": []}})[2]

# 没结算：当天、半夜、第二天盘中
old = dict(paper__settled="2026-12-23", paper__decided="2026-12-23")
bad, need, _ = go(**old)
assert "settle" in need and "12-24 收盘还没结算" in bad[0]
assert "settle" in go(**old, now=T("2026-12-25T00:40"))[1] and C.can_settle(T("2026-12-25T00:40"))
assert "补不了" in go(**old, now=T("2026-12-25T10:00"), days=[*DAYS, "2026-12-25"])[0][0] and not C.can_settle(T("2026-12-25T10:00"))
assert go(now=T("2026-12-25T10:00"), days=[*DAYS, "2026-12-25"])[0] == []                                  # 盘中：看的是昨天，正常
# 休市：最近一个交易日还是 12-24
assert go(now=T("2027-01-01T15:21"), fund=[run("2026-12-28T16:00")])[0] == []

# 名单没记全、ETF 没价格、网页没更新、规则变了、提醒失败、回撤太大、冻结到期
assert go(tape__sig={"FD": ["a"], "ETF": ["sh511010"]})[1] == {"names"}
assert go(tape__px={})[1] == {"names"} and go(tape__d="2026-12-23")[1] == {"names"}
assert "没更新" in go(web__date="2026-12-23")[0][0] and "没更新" in go(web__mode="intraday")[0][0]
assert "参数变了" in go(web__freeze={"ok": False, "until": "2027-06-22", "changed": ["参数变了"]})[0][0] and "没有核对结果" in go(web__freeze=None)[0][0]
assert "失败" in go(note=[run("2026-12-24T15:03", conclusion="failure")])[0][0]
assert "25%" in go(paper__combos={"MX": {"nav": [["a", 100.0, 1], ["b", 74.0, 1]]}})[0][0]
assert "到期" in go(now=T("2027-06-22T15:21"), days=[*DAYS[:-1], "2026-12-24"], fund=[run("2027-06-20T10:00")])[0][0]

# 财报更新：周一看上个周六以来有没有跑成
mon = dict(now=T("2026-12-28T15:21"), days=[*DAYS, "2026-12-25", "2026-12-28"], paper__settled="2026-12-28", paper__decided="2026-12-28", web__date="2026-12-28", tape__d="2026-12-28")
assert go(**mon)[1] == {"fund"}                                                                            # 上次是周四跑的，周六没来
assert go(**mon, fund=[run("2026-12-26T09:50", "schedule")])[0] == []
assert go(**mon, fund=[run("2026-12-28T15:25", conclusion=None, status="in_progress")])[0] == []
assert go(**mon, fund=[run("2026-12-28T15:25", conclusion="failure"), run("2026-12-26T09:50", conclusion="failure")])[1] == set()   # 失败两次就不再试，告诉用户
assert "失败两次" in go(**mon, fund=[run("2026-12-28T15:25", conclusion="failure"), run("2026-12-26T09:50", conclusion="failure")])[0][0]
assert "1500 只没取到" in go(**mon, fund=[run("2026-12-26T09:50")], fund_failed=1500)[0][0]
assert go(now=T("2026-12-26T21:21"), fund=[])[1] == set()                                                  # 周六当天还没轮到，不催

# GitHub 连续 5 个交易日自己跑了收盘那次
every = [run(f"{d}T15:45", "schedule") for d in DAYS]
assert "可以停掉" in go(pick=every)[2] and "可以停掉" not in go(pick=every[:-1])[2]
# 日线晚更新：实时行情说今天有交易，就按今天算
C.get = lambda u: b'v="x~20261224161409~"' if "qt.gtimg" in u else b'{"data": {"sh000300": {"day": [["2026-12-22"], ["2026-12-23"]]}}}'
assert C.trade_days() == ["2026-12-22", "2026-12-23", "2026-12-24"]

# 补跑：没有在跑的就触发一次、等到它完成；已经有在跑的就只等，不重复触发；等太久就先退出
clock = [0.0]
C.time.time, C.time.sleep = lambda: clock[0], lambda s: clock.__setitem__(0, clock[0] + s)
sent = []


def fake(active, takes):
    """active：一开始就有一次在跑；takes：跑多少秒完成。"""
    state = {"start": 0.0 if active else None}
    clock[0] = 0.0
    sent.clear()

    def item(i, done):
        return {"id": i, "event": "workflow_dispatch", "status": "completed" if done else "in_progress", "conclusion": "success" if done else None, "created_at": "2026-12-24T07:21:00Z"}

    def gh(path, *args):
        done = state["start"] is not None and clock[0] - state["start"] >= takes
        if path.endswith("/dispatches"):
            sent.append(args)
            state["start"] = clock[0]
            return None
        if path.startswith("actions/runs/"):
            assert path == "actions/runs/2"
            return item(2, done)
        return {"workflow_runs": ([item(2, done)] if state["start"] is not None else []) + [item(1, True)]}
    C.gh = gh


fake(False, 150)
assert C.settle(0.0) == "success" and len(sent) == 1 and 150 <= clock[0] < 200
fake(False, 150)
assert C.settle(0.0, "-f", "inputs[force]=true") == "success" and "inputs[force]=true" in sent[0]
fake(True, 60)
assert C.settle(0.0) == "success" and sent == []
fake(False, 5000)
assert C.settle(0.0) is None and len(sent) == 1 and clock[0] < C.LIMIT + 30


def main_with(states, result, fix=True):
    """整个流程：第一次看到 states[0]，补跑之后看到 states[1]。返回（退出码，补跑了几次，财报触发了几次）。"""
    it, calls, fund = iter(states), [], []
    C.look, C.settle, C.start = lambda: next(it), lambda t0, *a: calls.append(a) or result, lambda *a: fund.append(a)
    sys.argv = ["check_daily.py"] + ["--fix"] * fix
    return C.main(), calls, fund


todo = {**copy.deepcopy(BASE), "paper": {**copy.deepcopy(BASE["paper"]), "settled": "2026-12-23", "decided": "2026-12-23"}}
assert main_with([todo, BASE], "success") == (0, [()], [])
assert main_with([todo, todo], "failure")[0] == 1
assert main_with([todo], None)[0] == 3                                                                     # 还没跑完：下次接着等
assert main_with([todo], "success", fix=False) == (1, [], [])                                              # 不带 --fix 就只看
assert main_with([{**todo, "now": T("2026-12-25T10:00"), "days": [*DAYS, "2026-12-25"]}], "success") == (1, [], [])       # 已经是第二天盘中：不触发
half = {**copy.deepcopy(BASE), "tape": {**BASE["tape"], "sig": {"FD": ["a"]}}}
assert main_with([half, BASE], "success")[1] == [()] and main_with([{**half, "now": T("2026-12-24T21:21")}, BASE], "success")[1] == [("-f", "inputs[force]=true")]
none = {**copy.deepcopy(BASE), "now": T("2026-12-28T21:21"), "days": [*DAYS, "2026-12-25", "2026-12-28"], "paper": {**BASE["paper"], "settled": "2026-12-28", "decided": "2026-12-28"},
        "web": {**BASE["web"], "date": "2026-12-28"}, "tape": {**BASE["tape"], "d": "2026-12-28"}}
assert main_with([none], "success") == (1, [], [(C.FUND,)])                                                # 结算好了才触发财报更新


def broke():
    raise RuntimeError("断网")


C.look = broke
assert C.main() == 1
print("每日检查测试通过")
