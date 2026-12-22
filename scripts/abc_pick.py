"""标准 A/B/C 开仓环境的稳健性检查：大盘均线 10/20/30 周 × 板块排名门槛，每组随机挑股 120 次取中位。结果见 reports/abc_env.md。"""
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT)]
import multiprocessing as mp,numpy as np,pandas as pd,yaml
import abc_optimize as ao,backtest as bt,small_account as sa
from anchor_vs_js import stats
from screener import sources,strategy
from legacy_abc import legacy
t0=time.time();cfg=legacy(yaml.safe_load(open(ROOT/"config.yaml",encoding="utf-8")))
ctx=bt.prepare(cfg,ao.START);w=ctx["w"];dates=ctx["dates"];codes=list(ctx["codes"])
res=strategy.compute(w,names=ctx["names"],factor=ctx["factor"],idx_close=ctx["idx_close"],cfg=cfg,ind_rank=ctx["ind_rank"],rs_rank=ctx["rsr"],fund=ctx["fund"])
s0=int(dates.searchsorted(ao.START));names=pd.Series(ctx["names"])
sa.G.update(O=w["open"].values,C=w["close"].ffill().values,H=w["high"].values,lim=np.array([sources.limit_pct(c,names.get(c,"")) for c in codes]),bc=cfg["backtest"],start_i=s0,is_last=None,rank_n=None)
print("TP/HOLD",sa.TP,sa.HOLD)
ir=ctx["ind_rank"].reindex(index=dates,columns=codes).values.astype(float)
mk={n:strategy.market_state(ctx["idx_close"],n)["ok"].reindex(dates).ffill().fillna(False).values.astype(bool)[:,None] for n in(10,20,30)}
mk["不看"]=np.ones((len(dates),1),bool);J=[]
for k in "ABC":
    base=res[f"buy_{k}"].fillna(False).values.astype(bool)
    for m,mv in mk.items():
        for s in(None,.5,.67,.8):
            S=base&mv&(True if s is None else np.nan_to_num(ir,nan=-1)>=s);S[:s0]=False
            sa.G[(k,m,s)]=S;J.append((k,m,s))
del res
print(f"准备 {time.time()-t0:.0f}s",flush=True)
with mp.get_context("fork").Pool(4) as p:
    for j in J:
        q=pd.DataFrame([stats(pd.Series(r[0],index=dates[s0:])) for r in p.map(sa.run_one,[(j,5,i) for i in range(120)],chunksize=10)])
        z=q.median();print(f"{j[0]} 大盘{j[1]} 板块{j[2]} | 年{sa.G[j].sum()/9.97:.0f} | 全{z.cagr:+.1%} 训{z.train:+.1%} 验{z.valid:+.1%} 回撤{z.mdd:.0%} | 随机25~75%分位 {q.cagr.quantile(.25):+.1%}~{q.cagr.quantile(.75):+.1%}",flush=True)
print(f"{time.time()-t0:.0f}s")
