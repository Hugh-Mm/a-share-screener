"""把 site/ 和最新数据组装成 _site/，供 GitHub Pages 发布。"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    src = ROOT / "_site_data" / "latest.json"
    if not src.exists():
        print("没有 _site_data/latest.json（本次没有运行选股），跳过")
        return 1
    out = ROOT / "_site"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "site", out)
    (out / "data").mkdir()
    shutil.copy(src, out / "data" / "latest.json")
    for name in ("backtest.json", "backtest_main.json", "capital_tiers.json", "risk.json", "ideas.json", "machine_rules.json", "other_rules.json", "capital_rows.json"):
        f = ROOT / "reports" / name
        if f.exists():
            shutil.copy(f, out / "data" / name)
    tape = ROOT / "data" / "portfolio" / "tape"
    if tape.exists():
        shutil.copytree(tape, out / "data" / "tape")
    # 给脚本和样式加版本号：浏览器发现版本变了就会重新下载，避免用到旧缓存
    ver = str(int(time.time()))
    html = (out / "index.html").read_text(encoding="utf-8")
    for f in ("app.js", "plan.js", "sim.js", "style.css", "vendor/lightweight-charts.standalone.production.js"):
        html = html.replace(f'"{f}"', f'"{f}?v={ver}"')
    (out / "index.html").write_text(html, encoding="utf-8")
    (out / ".nojekyll").write_text("")
    print("网站已生成：", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
