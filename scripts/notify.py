"""每日清单的手机提醒：在本仓库的 Issue"守拙号 · 每日清单"里 @仓库主人，GitHub 手机应用会弹推送。由 .github/workflows/notify.yml 运行。

  1) 收盘数据更新后：三策略组合（2 万元纸上账户）第二天要买卖什么。没有要做的事就不发。
  2) 交易日 16:40 还没有当天的收盘数据：提醒数据没更新，先不要照旧清单买。
内容只来自仓库里公开的纸上账户，不含任何人的真实持仓；自己的股数以网页"持仓"页为准。
同一天同一件事只发一次：编号写在评论的隐藏注释里，只认 github-actions[bot] 发的。

    python scripts/notify.py --dry      # 只打印，不发送
    python scripts/notify.py --test     # 发一条测试提醒
只用 Python 标准库。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TITLE, BOT = "守拙号 · 每日清单", "github-actions[bot]"
SITE = "https://hugh-mm.github.io/a-share-screener/#hold"
NAMES = {"JS": "静水回踩", "DL": "独立思考", "AN": "压舱石"}


def now_bj() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=8)


def trade_date() -> str | None:
    """沪深300 最近一次行情的日期（判断今天是不是交易日）。取不到返回 None。"""
    for i in range(3):
        try:
            req = urllib.request.Request("https://qt.gtimg.cn/q=sh000300", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                m = re.search(r"~(20\d{6})\d{6}~", r.read().decode("gbk", "ignore"))
            if m:
                return f"{m[1][:4]}-{m[1][4:6]}-{m[1][6:]}"
        except (urllib.error.URLError, TimeoutError) as e:
            print("行情日期没取到：", e, file=sys.stderr)
        time.sleep(3 * (i + 1))
    return None


def daily(state: dict) -> str | None:
    """明天要做的事；没有就返回 None。"""
    sells, buys = [], []
    for k, name in NAMES.items():
        b = state["books"].get(f"S.MX.{k}")
        if not b:
            continue
        held = {p["code"]: p for p in b["positions"]}
        for o in b["pending_sells"]:
            p = held.get(o["code"], {})
            sells.append(f"- 卖出 **{p.get('name') or o['code']}**（{o['code'][2:]}）{p.get('shares', '')} 股 · {name} · {o.get('reason', '')}")
        for o in b["pending_buys"]:
            if not o.get("backup"):
                buys.append(f"- 买入 **{o['name']}**（{o['code'][2:]}）· {name} · 收盘价 {o['signal_px']:.2f}" if o.get("signal_px") else f"- 买入 **{o['name']}**（{o['code'][2:]}）· {name}")
    if not sells and not buys:
        return None
    return "\n".join([f"{state['decided']} 收盘后的清单，**下一个交易日开盘**执行：", "", *sells, *buys, "",
                      "先卖后买；开盘涨停就放弃，没赶上开盘不要追。", f"这是 2 万元组合账户的单子，你自己买多少股、哪些已经有了，看网页：{SITE}"])


def api(path: str, data: dict | None = None):
    repo = os.environ["GITHUB_REPOSITORY"]
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}{path}", data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "Accept": "application/vnd.github+json", "User-Agent": "a-share-notify"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


def send(tag: str, body: str) -> None:
    owner = os.environ["GITHUB_REPOSITORY"].split("/")[0]
    issue = next((x for x in api(f"/issues?state=all&creator={BOT.replace('[', '%5B').replace(']', '%5D')}&per_page=50") if x["title"] == TITLE and "pull_request" not in x), None)
    mark = f"<!-- {tag} -->"
    if issue:
        page = max(1, -(-issue["comments"] // 100))
        old = [c["body"] or "" for q in {page, max(1, page - 1)} for c in api(f"/issues/{issue['number']}/comments?per_page=100&page={q}") if c["user"]["login"] == BOT]
        if any(mark in c for c in old):
            print("已经发过：", tag)
            return
    else:
        issue = api("/issues", {"title": TITLE, "body": "每个交易日收盘后，有要买卖的就在这里提醒。手机上装 GitHub 应用并打开“直接提及”通知，就会收到推送。\n\n只含公开的纸上账户内容，不含真实持仓，不构成投资建议。"})
    api(f"/issues/{issue['number']}/comments", {"body": f"@{owner} {body}\n\n{mark}"})
    print("已发送：", tag)


def plan(state: dict, now: dt.datetime, traded: str | None) -> tuple[str, str] | None:
    """现在该发什么：(编号, 正文)；不用发返回 None。traded = 最近一次行情的日期。"""
    today, done = f"{now:%Y-%m-%d}", state.get("decided")
    if done and done in (today, traded):            # 当天的；或者半夜、周末才补上结算的：之后还没开过盘，清单仍然有效
        body = daily(state)
        return (f"list:{done}", body) if body else None
    if traded == today and now.strftime("%H:%M") >= "16:30":
        return f"stale:{today}", f"今天（{today}）收盘的数据到现在还没更新，网页上还是 {state.get('decided')} 的清单。**先不要照旧清单买**，等更新后再看：{SITE}"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    state = json.loads((ROOT / "data" / "portfolio" / "paper.json").read_text(encoding="utf-8"))
    now = now_bj()
    if args.test:
        out = (f"test:{now:%Y%m%d%H%M}", f"测试提醒：能在手机上看到这条，就说明推送开好了。\n\n{daily(state) or '现在没有要做的事。'}")
    else:
        out = plan(state, now, trade_date() if state.get("decided") != f"{now:%Y-%m-%d}" else None)
    if not out:
        print("没有要提醒的事")
    elif args.dry:
        print(out[0], out[1], sep="\n")
    else:
        send(*out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
