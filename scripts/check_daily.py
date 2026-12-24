"""每个交易日的定时检查，一条命令做完：收盘结算、网页、规则指纹、每日记录、手机提醒、每周财报更新。

    python scripts/check_daily.py          # 只看
    python scripts/check_daily.py --fix    # 没结算就补跑并等它完成；名单没记全、财报没更新也会触发一次
输出几行结论，最后一行是"结论"。退出码：0 正常，1 有问题（带 ⚠ 的行），3 补跑还没完成，过几分钟再运行一次同样的命令。
由 Claude 的"A 股每日检查"对话在 15:21 和 21:21 运行。只用 Python 标准库和 gh 命令，不需要克隆仓库。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO, SITE = "Hugh-Mm/a-share-screener", "https://hugh-mm.github.io/a-share-screener/data/latest.json"
PICK, NOTE, FUND = "screener.yml", "notify.yml", "fundamentals.yml"
LIMIT = 540                      # 最多等 9 分钟（一条命令最长 10 分钟）


def bj(s: str | None = None) -> dt.datetime:
    t = dt.datetime.fromisoformat(s.replace("Z", "+00:00")) if s else dt.datetime.now(dt.timezone.utc)
    return (t + dt.timedelta(hours=8)).replace(tzinfo=None)


def gh(path: str, *args: str):
    for k in range(3):
        r = subprocess.run(["gh", "api", f"repos/{REPO}/{path}", *args], capture_output=True, text=True, timeout=60)
        if r.returncode == 0:
            return json.loads(r.stdout) if r.stdout.strip() else None
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"GitHub 没有回应 {path}：{r.stderr.strip()[:150]}")


def get(url: str) -> bytes:
    for k in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
                return r.read()
        except OSError as e:
            err = e
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"取不到 {url[:60]}：{err}")


def raw(path: str):
    return gh(f"contents/{path}", "-H", "Accept: application/vnd.github.raw")


def runs(wf: str, n: int) -> list[dict]:
    return [{k: r[k] for k in ("id", "event", "status", "conclusion")} | {"t": bj(r["created_at"])} for r in gh(f"actions/workflows/{wf}/runs?per_page={n}")["workflow_runs"]]


# ---------------------------------------------------------------- 判断（不联网，见 scripts/test_check.py）

def due(days: list[str], now: dt.datetime) -> str:
    """已经收盘的最近一个交易日。days：沪深300 最近几根日线的日期，盘中会带上今天。"""
    return [d for d in days if d < f"{now:%Y-%m-%d}" or f"{now:%H:%M}" >= "15:00"][-1]


def can_settle(now: dt.datetime) -> bool:
    """现在触发能不能补上：工作日 8:30 到 15:00 行情可能已经换成新的一天，补不了（和 run.py 的 overdue 一致）。"""
    return now.weekday() >= 5 or not "08:30" <= f"{now:%H:%M}" < "15:00"


def fund_state(rs: list[dict], now: dt.datetime) -> str:
    """上个周六以来的财报更新：ok 跑成了，running 正在跑，bad 连着失败两次，none 没跑。"""
    sat = (now - dt.timedelta(days=(now.weekday() - 5) % 7)).replace(hour=0, minute=0, second=0, microsecond=0)
    x = [r for r in rs if r["t"] >= sat]
    if any(r["conclusion"] == "success" for r in x):
        return "ok"
    if any(r["status"] != "completed" for r in x):
        return "running"
    return "bad" if len(x) >= 2 else "none"


def judge(f: dict) -> tuple[list[tuple[bool, str]], set[str]]:
    """返回（每一行：是否正常、文字），（需要补做的事：settle / names / fund）。"""
    now, P, W, T = f["now"], f["paper"], f["web"], f["tape"]
    day = max(due(f["days"], now), P.get("decided") or "")
    out, need = [], set()
    md = day[5:]
    if P.get("settled") == P.get("decided") == day:
        first = [r for r in sorted(f["pick"], key=lambda r: r["t"]) if r["conclusion"] == "success" and f"{r['t']:%Y-%m-%d %H:%M}" >= f"{day} 15:00"]
        who = f"{first[0]['t']:%m-%d %H:%M} {'GitHub 自动' if first[0]['event'] == 'schedule' else '补跑'}" if first else "时间不详"
        out.append((True, f"{md} 收盘已结算（{who}）"))
        todo = sum(len(b["pending_sells"]) + sum(not o.get("backup") for o in b["pending_buys"]) for k, b in P["books"].items() if k.startswith("S.MX."))
        out.append((True, f"下一个交易日要买卖 {todo} 笔，看手机清单和\"今天\"页" if todo else "下一个交易日没有要买卖的"))
        lost = [k for k in ("FD", "ML", "ETF") if T.get("d") != day or not T["sig"].get(k)] + [c for c in T.get("sig", {}).get("ETF", []) if c not in T["px"]]
        out.append((not lost, f"新做法的名单没记全：{lost}" if lost else "每日记录齐全"))
        if lost:
            need.add("names")
        ok = W.get("date") == day and W.get("mode") == "close"
        out.append((ok, f"网页是 {W.get('date')} {'收盘' if W.get('mode') == 'close' else '盘中'}的数据" + ("" if ok else "，没更新到最近一个交易日收盘")))
    else:
        need.add("settle")
        out.append((False, f"{md} 收盘还没结算（现在结算到 {P.get('decided')}）" + ("" if can_settle(now) else "。现在补不了：行情已经换成新的一天，等今天 15:00 接着结算")))
    z = W.get("freeze") or {}
    out.append((bool(z.get("ok")), "规则和冻结时一致" if z.get("ok") else f"规则和冻结时不一样，或者没核对成：{(z.get('changed') or ['网页里没有核对结果'])[:5]}"))
    if z.get("until") and f"{now:%Y-%m-%d}" >= z["until"]:
        out.append((False, f"冻结期 {z['until']} 到期：该按 ROADMAP 把所有账户放在一起比较，决定\"今天\"页跟谁（提醒一次就够）"))
    nav = [x[1] for x in P["combos"]["MX"]["nav"]]              # 日期、净值、沪深300
    dd = nav[-1] / max(nav) - 1
    out.append((dd > -0.25, f"三策略组合离最高点 {dd * 100:.1f}%" + ("" if dd > -0.25 else "，超过 25%：规则写明先暂停买入，核对实盘和回测")))
    last = next((r for r in f["note"] if r["status"] == "completed"), None)
    out.append((bool(last) and last["conclusion"] == "success", "手机提醒程序正常" if last and last["conclusion"] == "success" else "手机提醒程序上一次运行失败"))
    s = fund_state(f["fund"], now)
    if now.weekday() < 5 or s != "none":                     # 周末那次可能还没轮到，周一再说
        bad = s == "ok" and (f.get("fund_failed") or 0) > 1000
        out.append((s in ("ok", "running") and not bad, {"ok": "本周财报更新跑过了", "running": "财报更新正在跑", "bad": "财报更新连着失败两次", "none": "上个周六以来财报更新没跑"}[s]
                    + (f"，但有 {f['fund_failed']} 只没取到" if bad else "")))
        if s == "none":
            need.add("fund")
    auto = [any(r["event"] == "schedule" and f"{d} 15:00" <= f"{r['t']:%Y-%m-%d %H:%M}" <= f"{d} 18:00" for r in f["pick"]) for d in [d for d in f["days"] if d <= day][-5:]]
    if len(auto) == 5 and all(auto):
        out.append((True, "GitHub 自己已经连续 5 个交易日跑了收盘那次：可以告诉用户，想省用量的话可以停掉这个检查"))
    return out, need


# ---------------------------------------------------------------- 取数、补跑

def trade_days() -> list[str]:
    """最近的交易日。日线和实时行情各问一次、合起来用：日线要是晚更新一会儿，不会把"今天还没结算"看成正常。"""
    def kline():
        j = json.loads(get("https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh000300,day,,,12,qfq"))["data"]["sh000300"]
        return [x[0] for x in j.get("day") or j["qfqday"]]

    def quote():
        d = re.search(rb"~(20\d{6})\d{6}~", get("https://qt.gtimg.cn/q=sh000300"))[1].decode()
        return [f"{d[:4]}-{d[4:6]}-{d[6:]}"]
    out, err = set(), None
    for fn in (kline, quote):
        try:
            out |= set(fn())
        except Exception as e:
            err = e
    if not out:
        raise RuntimeError(f"沪深300 的行情日期取不到：{err}")
    return sorted(out)


def look() -> dict:
    now = bj()
    jobs = {"days": trade_days, "paper": lambda: raw("data/portfolio/paper.json"), "web": lambda: json.loads(get(f"{SITE}?v={int(time.time())}")),
            "pick": lambda: runs(PICK, 100), "note": lambda: runs(NOTE, 5), "fund": lambda: runs(FUND, 5)}
    with ThreadPoolExecutor(6) as ex:
        f = {k: ex.submit(v) for k, v in jobs.items()}
        f = {k: v.result() for k, v in f.items()} | {"now": now}
    f["tape"] = raw(f"data/portfolio/tape/{due(f['days'], now)[:7]}.json")["days"][-1]
    ok = next((r for r in f["fund"] if r["conclusion"] == "success" and now - r["t"] < dt.timedelta(days=4)), None)
    if ok:
        log = subprocess.run(["gh", "run", "view", str(ok["id"]), "-R", REPO, "--log"], capture_output=True, text=True, timeout=90).stdout
        m = re.search(r"完成，用时 \d+s，失败 (\d+) 只", log)
        f["fund_failed"] = int(m[1]) if m else None
    return f


def start(wf: str, *args: str) -> None:
    gh(f"actions/workflows/{wf}/dispatches", "-X", "POST", "-f", "ref=main", *args)


def settle(t0: float, *args: str) -> str | None:
    """已经有一次在排队或在跑就等它，没有就触发一次。返回结果；没等到返回 None。"""
    act = [r for r in runs(PICK, 10) if r["status"] != "completed"]
    if act:
        rid = act[0]["id"]
        print(f"已经有一次在跑（{act[0]['t']:%H:%M} 开始的），等它完成", flush=True)
    else:
        old = {r["id"] for r in runs(PICK, 10)}
        start(PICK, *args)
        rid = None
        while rid is None and time.time() - t0 < LIMIT:
            time.sleep(4)
            rid = next((r["id"] for r in runs(PICK, 5) if r["id"] not in old), None)
        print("已触发补跑，等它完成", flush=True)
    while rid and time.time() - t0 < LIMIT:
        r = gh(f"actions/runs/{rid}")
        if r["status"] == "completed":
            return r["conclusion"]
        time.sleep(10)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix", action="store_true")
    fix, t0 = ap.parse_args().fix, time.time()
    try:
        f = look()
    except Exception as e:
        print("⚠ 检查没做成：", str(e)[:200], "\n结论：有 1 处要说明：数据取不到，过几分钟再运行一次")
        return 1
    out, need = judge(f)
    did = []
    if fix and ("settle" in need and can_settle(f["now"]) or "names" in need):
        late = "names" in need and not "09:25" <= f"{f['now']:%H:%M}" <= "18:00"
        c = settle(t0, *(["-f", "inputs[force]=true"] if late else []))
        if c is None:
            print("补跑还没完成（要补日线时约 15 分钟；财报更新在跑时要排队），过几分钟再运行一次同样的命令")
            return 3
        did.append(f"补跑{'成功' if c == 'success' else '失败，看日志：gh run list --workflow ' + PICK + ' -R ' + REPO}")
        f = look()
        out, need = judge(f)
    if fix and "fund" in need and "settle" not in need:
        start(FUND)
        did.append("财报更新没跑，已触发一次（约一小时，下次检查再看结果）")
    print(f"现在 {f['now']:%Y-%m-%d %H:%M}（北京时间），最近一个收盘的交易日 {due(f['days'], f['now'])}")
    for ok, s in out:
        print("✓" if ok else "⚠", s)
    for s in did:
        print("→", s)
    bad = [s for ok, s in out if not ok]
    print("结论：" + ("一切正常" if not bad else f"有 {len(bad)} 处要说明：" + "；".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
