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
    for name in ("backtest.json", "experiments.json"):
        f = ROOT / "reports" / name
        if f.exists():
            shutil.copy(f, out / "data" / name)
    (out / ".nojekyll").write_text("")
    print("网站已生成：", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
