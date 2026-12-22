"""2 万元账户测试第 1 步：真实股价和各规则的信号（需要 c1.py 跑过、以及 abc_mix / best_grid / short_factors 的缓存）"""
from c_common import *
import abc_mix as m,best_grid as b,yaml
from screener import store
m.K.update(pd.read_pickle(m.CACHE));K=m.K;d,codes,s0=K["dates"],list(K["codes"]),K["start_i"]
a2=m.P_("低换手 70%","低 PB 70%")+(("排","波动小",10),);b1=m.D_("近期超卖或底背离","MACD柱拐头")+(("排","换手低",10),);c1=m.D_("突破箱体上沿")+m.P_("低换手 50%")+(("排","市值小",10),)
sig={"A":m.mask("A",a2),"B":m.mask("B",b1),"C":m.mask("C",c1),"JS":np.load(S+"c_js_sig.npz")["J"]}
out=dict(dates=d,codes=codes,s0=s0,O=K["O"].astype(np.float64),C=K["C"].astype(np.float64),H=K["H"].astype(np.float32),lim=K["lim"],sig={k:{t:np.flatnonzero(v[t]) for t in range(s0,len(d))} for k,v in sig.items()})
FT=store.hist_wide("factor",d,codes);cur=store.read_meta("factors").set_index("code")["factor"].reindex(codes)
print("缺历史因子的格子",round(float(FT.isna().values[s0:].mean()),3));out["F"]=FT.bfill().fillna(cur).values.astype(np.float64)
i=codes.index("sh600519")
for x in("2017-01-03","2021-02-10","2024-06-28"):
    t=d.searchsorted(pd.Timestamp(x));print("茅台",d[t].date(),round(out["C"][t,i]/out["F"][t,i],2))
K.clear()
Z=pd.read_pickle(S+"short_cache.pkl");m5=pd.Series(np.log1p(np.nan_to_num(Z["mk"]))).rolling(5).sum().values;sg=(Z["ndt"]>=50)|(m5<=-.05)
sc=np.where(Z["U"]&~Z["js"]&~Z["blue"]&~Z["lossy"],Z["score"],-np.inf);dl={}
for t in np.flatnonzero(sg):
    if t>=s0:q=np.argsort(-sc[t],kind="stable")[:60];dl[int(t)]=q[np.isfinite(sc[t,q])]
out["DL"]=dl;del Z,sc
Q=pd.read_pickle(b.CACHE);D=Q["D"];wk=[i for i in range(s0-1,len(d)-1) if D["is_last"][i]];U=Q["univ"]&~Q["lossy"];TN=Q["turn"][120]
out["AN"]={int(t):(lambda r:r[np.isfinite(np.where(U[t],TN[t],np.nan)[r])])(np.argsort(np.where(U[t],TN[t],np.inf),kind="stable")[:60]) for t in wk};out["wk"]=wk
pd.to_pickle(out,S+"s0.pkl");print("ok",len(dl),len(wk))
