"""龙头池：强势板块里的龙头股（选股池，买点另议）。

条件（config.yaml → leaders，2026-12 与用户确认）：
  板块   所在申万一级、二级行业的 20 日涨幅都在前 30%，且行业等权指数站上 20 日线
  龙头   涨幅龙头：5/10/20 日涨幅在本二级行业前 5%（任意一个）
         价值龙头：PE(TTM) > 0、在本二级行业最低 20%，且最新一季扣非同比增长
  量价   过去 20 天上涨日均量 ÷ 下跌日均量 ≥ 1.3
  趋势   周线向上
  防过热 离 20 日线不超过 20%，近 20 日涨幅不超过 50%
  基本面 排除最近 4 个单季度扣非净利润都 < 0
  流动性 流通市值 ≥ 10 亿，20 日平均成交额 ≥ 3000 万
  排雷   30 天内大额解禁、大股东质押 > 50%（质押只在实盘）
  排名分 = 一级行业强度 + 二级行业强度 + 二级行业内涨幅排名（三个周期里最好的），各 0~1
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import indicators as ind


def sector_index(r: pd.DataFrame, members: pd.Series, eligible: pd.DataFrame) -> pd.DataFrame:
    """行业等权指数（日期 × 行业）。r：个股日收益；只用上市满 60 天的股票。"""
    rr = r.where(eligible).clip(-0.21, 0.21)
    m = members.reindex(rr.columns).dropna()
    daily = rr[m.index].T.groupby(m.values).mean().T.fillna(0.0)
    return (1 + daily).cumprod()


def group_rank(x: pd.DataFrame, members: pd.Series, ascending: bool = False):
    """每天在每个行业内排名。返回 (名次, 该行业当天有数据的股票数)，形状同 x。"""
    pos = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    cnt = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    m = members.reindex(x.columns)
    for g, cols in m.groupby(m).groups.items():
        sub = x[cols]
        pos[cols] = sub.rank(axis=1, ascending=ascending, method="min")
        cnt[cols] = np.repeat(sub.notna().sum(axis=1).values[:, None], len(cols), axis=1)
    return pos, cnt


def compute(*, close, volume, qfq_close, names, industry: pd.DataFrame, trend, amt20, fund: dict,
            pe_in: dict, total_shares: pd.Series, cfg: dict, pledge: pd.Series | None = None) -> dict:
    """close/volume：后复权宽表；qfq_close：前复权收盘（算市值）。返回各条件宽表和 pool、score。"""
    L = cfg["leaders"]
    codes = close.columns
    cf = close.ffill()
    r = close / ind.prev_valid(close) - 1
    bars = close.notna().cumsum()
    eligible = bars >= 60
    names = names.reindex(codes).fillna("")
    not_st = ~(names.str.upper().str.contains("ST") | names.str.contains("退")).values

    sw1 = industry.set_index("code")["industry"].reindex(codes)
    sw2 = industry.set_index("code")["sw2"].reindex(codes) if "sw2" in industry else sw1

    # ---- 板块强势
    def strong(members):
        idx = sector_index(r, members, eligible)
        ret = idx / idx.shift(20) - 1
        rk = ret.rank(axis=1, pct=True)
        above = idx > idx.rolling(L["sector_ma"], min_periods=L["sector_ma"]).mean()
        ok = (rk >= 1 - L["sector_top"]) & above
        m = members.reindex(codes)
        to_stock = lambda f: pd.DataFrame(f.reindex(columns=m.values).values, index=f.index, columns=codes)  # noqa: E731
        return to_stock(ok).fillna(False).astype(bool), to_stock(rk), idx
    s1_ok, s1_rk, idx1 = strong(sw1)
    s2_ok, s2_rk, idx2 = strong(sw2)
    sector_ok = s1_ok & s2_ok

    # ---- 涨幅龙头（二级行业内前 5%，至少 1 只）
    lead = {}
    best_pct = None
    for n in L["periods"]:
        ret = (cf / cf.shift(n) - 1).where(eligible & close.notna())
        pos, cnt = group_rank(ret, sw2, ascending=False)
        lim = np.maximum(1, np.ceil(cnt * L["leader_top"]))
        lead[n] = (pos <= lim).fillna(False)
        pct = 1 - (pos - 1) / cnt                          # 1 = 第一名
        best_pct = pct if best_pct is None else np.fmax(best_pct, pct)

    # ---- 价值龙头
    mv_total = qfq_close * total_shares.reindex(codes).values
    np_ttm = pe_in["np_ttm"].reindex(index=close.index, columns=codes)
    pe = (mv_total / np_ttm).where(np_ttm > 0)
    pe_pos, pe_cnt = group_rank(pe.where(eligible), sw2, ascending=True)
    value = (pe_pos <= np.maximum(1, np.floor(pe_cnt * L["pe_bottom"]))) & \
        (pe_in["dedt_yoy"].reindex(index=close.index, columns=codes) > 0)
    value = value.fillna(False)

    leader = lead[L["periods"][0]].copy()
    for n in L["periods"][1:]:
        leader |= lead[n]
    any_leader = leader | value

    # ---- 量价：上涨日均量 / 下跌日均量
    k = L["updown_days"]
    up_v = volume.where(r > 0).rolling(k, min_periods=5).mean()
    dn_v = volume.where(r < 0).rolling(k, min_periods=5).mean()
    updown = up_v / dn_v
    vol_ok = updown >= L["updown_ratio"]

    # ---- 防过热
    ma20 = close.rolling(20, min_periods=20).mean()
    dist = close / ma20 - 1
    ret20 = cf / cf.shift(20) - 1
    cool = (dist <= L["max_dist_ma20"]) & (ret20 <= L["max_ret20"])

    # ---- 基本面、流动性、排雷
    ls = fund.get("loss_streak")
    loss_bad = (ls >= L["loss_quarters"]).fillna(False) if ls is not None else False
    fmv = fund.get("float_mv")
    liquid = (amt20 >= L["min_amount"])
    if fmv is not None:
        liquid &= fmv >= L["min_float_mv"]
    risk = fund.get("unlock_bad", pd.DataFrame(False, index=close.index, columns=codes)).fillna(False)
    if pledge is not None and len(pledge):
        bad = (pledge.reindex(codes) > cfg["fundamental"].get("pledge_max", 0.5)).values
        risk = risk | bad

    base = eligible & close.notna() & not_st
    conds = {"sector": sector_ok, "leader": any_leader, "volume": vol_ok, "trend": trend.fillna(False),
             "cool": cool.fillna(False), "profit": ~loss_bad, "liquid": liquid.fillna(False), "risk": ~risk}
    pool = base.copy()
    for v in conds.values():
        pool &= v
    score = s1_rk.fillna(0) + s2_rk.fillna(0) + best_pct.fillna(0)
    return dict(pool=pool, score=score, conds=conds, base=base, lead=lead, value=value, pe=pe, updown=updown,
                dist=dist, ret20=ret20, s1_rk=s1_rk, s2_rk=s2_rk, sector_ok=sector_ok, best_pct=best_pct,
                idx1=idx1, idx2=idx2, sw1=sw1, sw2=sw2)
