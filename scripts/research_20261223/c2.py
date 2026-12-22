"""第 2 步：独立思考的每日净值（需要 short_factors.py 的缓存）"""
from c_common import *
import panic as pn,yaml
Z=pd.read_pickle(S+"short_cache.pkl");dates=Z["dates"];s0=int(dates.searchsorted(pd.Timestamp("2017-01-01")))
m5=pd.Series(np.log1p(np.nan_to_num(Z["mk"]))).rolling(5).sum().values;sig=(Z["ndt"]>=50)|(m5<=-.05)
sc=np.where(Z["U"]&~Z["js"]&~Z["blue"]&~Z["lossy"],Z["score"],-np.inf);M=np.zeros_like(Z["U"])
for t in np.flatnonzero(sig):M[t,np.argsort(-sc[t],kind="stable")[:5]]=True
M2=np.zeros_like(M)
for t in np.flatnonzero(sig):
    q=np.argsort(-sc[t],kind='stable')[:20];M2[t,q[np.isfinite(sc[t,q])]]=True
bc=yaml.safe_load(open(str(ROOT)+"/config.yaml"))["backtest"]
pn.G.update(O=Z["O"],C=Z["C"],H=Z["H"],L=Z["L"],T=Z["T"]&np.isfinite(Z["O"]),LIM=Z["LIM"],s0=s0,bc=bc,pools={"m":M,"t":M2},sig=sig)
c,eps,_=pn.account(("m",10,None,None,"one",0));pd.to_pickle(dict(dates=dates[s0:],c=c,eps=[(t-s0,r) for t,r in eps]),S+"c2.pkl");print("c2 ok",len(eps))

with mp.get_context("fork").Pool(2) as p:r=p.map(pn.account,[("t",10,None,None,"one",i) for i in range(60)])
pd.to_pickle([(a.astype(np.float32),[(t-s0,x) for t,x in e]) for a,e,_ in r],S+"c2r.pkl");print("rand ok")
