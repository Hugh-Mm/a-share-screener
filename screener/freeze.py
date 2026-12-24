"""规则冻结：给所有选股、买卖规则存一份指纹，每次运行自动核对（用户 2026-12-24 要求"最后检查一次，然后冻结"，到 2027-06-22）。

    python -m screener.freeze           # 核对。一致就输出一句话；不一致就列出哪里变了，退出码 1
    python -m screener.freeze save      # 重新存。只在两种情况下用：修错（先在 ROADMAP 写清楚改了什么），或者用户同意改规则（之前的记录作废）

存三部分：config.yaml 的全部参数；算信号、下单、记账的程序；机器选股的模型文件。
空行和整行注释的改动不算。冻结时的样子在 data/freeze.json。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "data" / "freeze.json"
CODE = [f"screener/{x}.py" for x in ("strategy", "indicators", "fundpanel", "fundamentals", "jingshui", "duli", "anchor", "simple", "abc_rules", "machine", "valuation", "paper", "tape")] + ["site/plan.js", "site/sim.js"]
SKIP = ("market.show", "paper.plan.extra.books.HF.about", "paper.plan.extra.books.HB.about", "paper.plan.extra.books.AS.about")      # 只管显示的，不算规则


def _flat(x, path="") -> dict:
    """把嵌套的参数摊平成 {"paper.books.JS.slots": 5, ...}，方便指出具体哪一条变了。"""
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out |= _flat(v, f"{path}.{k}" if path else str(k))
        return out
    return {path: x}


def _code(p: Path) -> str:
    keep = [r.rstrip() for r in p.read_text(encoding="utf-8").splitlines() if r.strip() and not r.strip().startswith(("#", "//"))]
    return hashlib.sha256("\n".join(keep).encode()).hexdigest()[:16]


def now(root: Path = ROOT) -> dict:
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    model = cfg["machine"]["model"]
    return {"config": {k: v for k, v in sorted(_flat(cfg).items()) if not k.startswith(SKIP)}, "code": {f: _code(root / f) for f in CODE},
            "model": {f"data/models/{model}.{x}": hashlib.sha256((root / "data" / "models" / f"{model}.{x}").read_bytes()).hexdigest()[:16] for x in ("txt", "json")}}


def check(root: Path = ROOT, file: Path | None = None) -> dict:
    """{"ok": 是否一致, "since", "until", "changed": [哪里变了]}。"""
    old, new = json.loads((file or FILE).read_text(encoding="utf-8")), now(root)
    out = []
    for k in sorted(set(old["config"]) | set(new["config"])):
        a, b = old["config"].get(k, "没有"), new["config"].get(k, "没有")
        if a != b:
            out.append(f"参数 {k}：{a} 变成 {b}")
    for part, name in (("code", "程序"), ("model", "模型文件")):
        out += [f"{name} {k} 改过" for k in sorted(set(old[part]) | set(new[part])) if old[part].get(k) != new[part].get(k)]
    return {"ok": not out, "since": old["since"], "until": old["until"], "changed": out}


def save(note: str = "") -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    f = cfg["paper"]["plan"]["freeze"]
    FILE.write_text(json.dumps({"since": f["since"], "until": f["until"], "note": note, **now()}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:2] == ["save"]:
        save(" ".join(sys.argv[2:]))
        print("已存。")
    r = check()
    print(f"规则冻结到 {r['until']}：" + ("和冻结时一致" if r["ok"] else "和冻结时不一样\n  " + "\n  ".join(r["changed"])))
    sys.exit(0 if r["ok"] else 1)
