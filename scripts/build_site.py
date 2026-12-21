"""把 site/ 和最新数据组装成 _site/，供 GitHub Pages 发布。"""
from __future__ import annotations

import shutil
import sys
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
    bt = ROOT / "reports" / "backtest.json"
    if bt.exists():
        shutil.copy(bt, out / "data" / "backtest.json")
    (out / ".nojekyll").write_text("")
    print("网站已生成：", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
