"""规则冻结核对（screener/freeze.py）的测试：改参数、改程序、换模型都要查得出来；只改注释和说明文字不算。运行：python scripts/test_freeze.py"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from screener import freeze  # noqa: E402

T = Path(tempfile.mkdtemp())
for f in ["config.yaml", *freeze.CODE, *freeze.now()["model"]]:
    (T / f).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / f, T / f)
F = T / "freeze.json"
F.write_text(json.dumps({"since": "2026-12-24", "until": "2027-06-22", **freeze.now(T)}, ensure_ascii=False), encoding="utf-8")


def after(name, a, b):
    """把一个文件里的 a 改成 b，看查出什么，再改回去。"""
    p = T / name
    old = p.read_text(encoding="utf-8")
    assert old.count(a) >= 1, (name, a)
    p.write_text(old.replace(a, b, 1), encoding="utf-8")
    r = freeze.check(T, F)["changed"]
    p.write_text(old, encoding="utf-8")
    return r


assert freeze.check(T, F) == {"ok": True, "since": "2026-12-24", "until": "2027-06-22", "changed": []}
r = after("config.yaml", "take_profit: 0.25, max_days: 60}", "take_profit: 0.30, max_days: 60}")
assert r == ["参数 paper.books.JS.take_profit：0.25 变成 0.3"], r
r = after("config.yaml", "split: {A: 0.25, FD: 0.25, ETF: 0.5}", "split: {A: 0.3, FD: 0.2, ETF: 0.5}")
assert len(r) == 2 and all("paper.plan.extra.books.HF.split" in x for x in r), r
r = after("config.yaml", "machine:\n", "machine:\n  new_rule: 1\n")
assert r == ["参数 machine.new_rule：没有 变成 1"], r
assert after("screener/anchor.py", "gap >= near", "gap > near") == ["程序 screener/anchor.py 改过"]
assert after("site/sim.js", "0.02 * tot", "0.05 * tot") == ["程序 site/sim.js 改过"]
assert after("data/models/pick_20261224.txt", "num_leaves=31", "num_leaves=30") == ["模型文件 data/models/pick_20261224.txt 改过"]
# 只改注释、空行、说明文字：不算
assert after("config.yaml", "paper:\n", "# 随便加一行\n\npaper:\n") == []
assert after("screener/anchor.py", "def should_rebalance", "# 注释\n\ndef should_rebalance") == []
assert after("config.yaml", "一半钱买股票：A 低波回调 3 只", "一半的钱买股票：A 低波回调 3 只") == []
# 仓库里现在的样子和存的一致
c = freeze.check()
print("冻结核对测试通过；仓库现在：" + ("和冻结时一致" if c["ok"] else "和冻结时不一样 " + str(c["changed"])))
