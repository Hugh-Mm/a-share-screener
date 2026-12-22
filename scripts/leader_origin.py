"""龙头（≥3 连板）在第一个涨停之前是什么样？能不能提前认出来？

    python scripts/leader_origin.py
需要 short_factors.py prep、flow_test.py prep 的缓存（COMBO_CACHE）。
对象：非 ST、上市满 120 天、20 日均成交额 ≥ 3000 万、流通市值 ≥ 10 亿、不含创业板。训练期 2017–2022，验证期 2023 至今。
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
BASE = Path(os.environ.get("COMBO_CACHE", tempfile.gettempdir()))
np.seterr(all="ignore")


def P(x, nd=1):
    return f"{x * 100:+.{nd}f}%"


def main():
    K, F = pd.read_pickle(BASE / "short_cache.pkl"), pd.read_pickle(BASE / "flow_cache.pkl")
    C, O, H, L, PC, T, LIM, r = (K[k] for k in ("C", "O", "H", "L", "PC", "T", "LIM", "r"))
    dates, n, m = K["dates"], *C.shape
    s0, sp = (int(dates.searchsorted(pd.Timestamp(x))) for x in ("2017-01-01", "2023-01-01"))
    cy = np.array([c[2:5] in ("300", "301", "302") for c in K["codes"]])
    U = K["Ucnt"] & ~cy[None]
    z = K["zt"] & T
    lb = np.zeros((n, m), np.int16)
    for t in range(1, n):
        lb[t] = np.where(z[t], lb[t - 1] + 1, 0)
    fin = np.zeros((n, m), np.int16)                       # 这一轮最终几连板（回看用）
    for t in range(n - 1, -1, -1):
        nxt = fin[t + 1] if t + 1 < n else 0
        fin[t] = np.where(z[t], np.where((t + 1 < n) & (lb[min(t + 1, n - 1)] > lb[t]), nxt, lb[t]), 0)
    first = (lb == 1) & np.vstack([U[:1] & False, U[:-1]])                       # 第一个涨停
    drag = first & (fin >= 3)
    val = K["fx"]["今日成交额"]
    sm = lambda x, k: pd.DataFrame(x).rolling(k, min_periods=int(k * .7)).sum().values  # noqa: E731
    Cd = pd.DataFrame(C)
    ind = pd.factorize(K["ind"])[0]
    izt = np.zeros((n, m), np.float32)
    for g in range(ind.max() + 1):
        q = ind == g
        izt[:, q] = (z & U)[:, q].sum(1, keepdims=True) / max(q.sum(), 1)
    fx = {"前5日涨幅": K["fx"]["5日涨幅"], "前20日涨幅": (Cd / Cd.shift(20) - 1).values, "前60日涨幅": (Cd / Cd.shift(60) - 1).values,
          "离250日高点": K["fx"]["离250日高点"], "20日波动": pd.DataFrame(r).rolling(20, min_periods=15).std().values, "5日换手": K["fx"]["5日换手"],
          "今日量/5日均量": K["fx"]["今日量/5日均量"], "当天涨幅": r, "60日涨停次数": K["fx"]["60日涨停次数"], "20日成交额": sm(val, 20) / 20,
          "主力净流入5日": sm(F["BIG"], 5) / sm(val, 5), "同行业涨停占比": izt, "波动收缩": K["fx"]["波动收缩(5/20日)"], "上影线": K["fx"]["今日上影线"], "行业5日涨幅": K["fx"]["行业5日涨幅"]}
    R = {k: pd.DataFrame(np.where(U, x, np.nan)).rank(axis=1, pct=True).values.astype(np.float32) for k, x in fx.items()}
    per = (("2017–2022", s0, sp), ("2023 至今", sp, n - 8))
    print("一、数量")
    for lab, a, b in per:
        nf, nd = first[a:b].sum(), drag[a:b].sum()
        c2 = (first & (fin >= 2))[a:b].sum()
        print(f"{lab}：第一个涨停 {nf} 次 → 走到 2 连板 {c2 / nf:.0%} → 3 连板以上 {nd / nf:.1%}（{nd} 次，每天约 {nd / (b - a):.1f} 只）；任意一只股票明天开始走出龙头的概率 {nd / U[a - 1:b - 1].sum():.3%}")
    print("\n二、第一个涨停的前一天，在全市场排第几（50 = 普通，100 = 最高）：后来的龙头 / 只有 1~2 板的")
    for k in R:
        o = []
        for lab, a, b in per:
            t, j = np.nonzero(drag[a:b])
            t2, j2 = np.nonzero((first & ~drag)[a:b])
            o.append(f"{np.nanmedian(R[k][t + a - 1, j]) * 100:.0f} / {np.nanmedian(R[k][t2 + a - 1, j2]) * 100:.0f}")
        print(f"{k} | " + " | ".join(o))
    for lab, a, b in per:
        t, j = np.nonzero(drag[a:b])
        t = t + a - 1
        print(lab, "龙头涨停前：前 20 日涨幅中位", P(np.nanmedian(fx["前20日涨幅"][t, j])), "离一年高点", P(np.nanmedian(fx["离250日高点"][t, j])), "60 天内有过涨停的", f"{np.nanmean(fx['60日涨停次数'][t, j] > 0):.0%}",
              "前一天涨跌中位", P(np.nanmedian(r[t, j])), "亏损股", f"{K['lossy'][t, j].mean():.0%}（全市场 {K['lossy'][a:b][U[a:b]].mean():.0%}）", "所在行业当天已有别的涨停", f"{(izt[t, j] > 0).mean():.0%}")

    # 三、只用前一天的数据，训练期拟合，验证期预测
    keys = list(R)
    tgt = np.zeros((n, m), bool)
    tgt[:-1] = drag[1:]
    rng = np.random.default_rng(0)

    def design(t, j):
        x = np.stack([np.nan_to_num(R[k][t, j], nan=.5) - .5 for k in keys], 1)
        return np.concatenate([np.ones((len(t), 1)), x, x ** 2 * 2], 1)
    t1, j1 = np.nonzero(tgt[s0:sp] & U[s0:sp])
    t0_, j0 = np.nonzero(~tgt[s0:sp] & U[s0:sp])
    pick = rng.choice(len(t0_), 60 * len(t1), replace=False)
    X = np.concatenate([design(t1 + s0, j1), design(t0_[pick] + s0, j0[pick])])
    y = np.r_[np.ones(len(t1)), np.zeros(len(pick))]
    w = np.zeros(X.shape[1])
    for _ in range(12):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + 1.0 * w
        w -= np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + np.eye(len(w)), g)
    print("\n三、只看前一天能知道的 15 项数据，用训练期拟合出\"最像龙头\"的打分，每天取最像的前 20 只，第二天开盘买")
    for lab, a, b in per:
        hit, tot, ge1, ret, ret5, base, cap, alld = 0, 0, 0, [], [], [], 0, 0
        for t in range(a, b):
            q = np.flatnonzero(U[t])
            if len(q) < 100:
                continue
            s = design(np.full(len(q), t), q) @ w
            top = q[np.argsort(-s)[:20]]
            hit += tgt[t, top].sum()
            alld += tgt[t, q].sum()
            ge1 += first[t + 1, top].sum()
            tot += 20
            buy = top[T[t + 1, top] & (O[t + 1, top] < C[t, top] * (1 + LIM[t + 1, top] - .003))]
            ret.append(np.nanmean(C[t + 3, buy] / O[t + 1, buy] - 1.003))
            ret5.append(np.nanmean(C[t + 5, buy] / O[t + 1, buy] - 1.003))
            base.append(tgt[t, q].mean())
        print(f"{lab}：20 只里明天开始走出龙头的 {hit / tot:.2%}（随便挑 {np.mean(base):.2%}，提高 {hit / tot / np.mean(base):.1f} 倍），即买 {tot / hit:.0f} 只才碰到 1 只；抓到全部龙头的 {hit / alld:.0%}；"
              f"第二天有涨停的 {ge1 / tot:.1%}；持有 3 天平均 {P(np.mean(ret), 2)}，5 天 {P(np.mean(ret5), 2)}（扣 0.3%）")

    print("\n四、等第一个涨停出现了，第二天再买呢？")
    for lab, a, b in per:
        t, j = np.nonzero(first[a:b])
        t = t + a
        k = T[t + 1, j]
        t, j = t[k], j[k]
        d = fin[t, j] >= 3
        lock = O[t + 1, j] >= C[t, j] * (1 + LIM[t + 1, j] - .003)
        gap = O[t + 1, j] / C[t, j] - 1
        y5 = C[np.minimum(t + 5, n - 1), j] / O[t + 1, j] - 1.003
        hi = H[t + 1, j] >= C[t, j] * (1 + LIM[t + 1, j] - .003)
        print(f"{lab}：后来的龙头，第二天开盘就涨停买不到的 {lock[d].mean():.0%}，其余平均高开 {P(gap[d & ~lock].mean())}；没成龙头的，买不到的只有 {lock[~d].mean():.0%}，平均高开 {P(gap[~d & ~lock].mean())}")
        b_ = ~lock
        print(f"   能买到的里面：龙头占 {d[b_].mean():.1%}，拿 5 天平均 {P(y5[b_ & d].mean())}；不是龙头的占 {1 - d[b_].mean():.1%}，平均 {P(y5[b_ & ~d].mean())}；合起来 {P(y5[b_].mean(), 2)}")
        i = izt[t, j]
        for nm, g in (("同行业涨停很多（占比 ≥5%）", i >= .05), ("平时成交额小、量放大 ≥2 倍", (K["fx"]["今日量/5日均量"][t, j] >= 2) & (R["20日成交额"][t, j] < .4)), ("高开 3%~7%", (gap >= .03) & (gap < .07)), ("低开", gap < 0)):
            q = g & b_
            print(f"   只买{nm}：{q.sum()} 次，龙头占 {d[q].mean():.1%}，5 天平均 {P(y5[q].mean(), 2)}，胜率 {(y5[q] > 0).mean():.0%}")


if __name__ == "__main__":
    main()
