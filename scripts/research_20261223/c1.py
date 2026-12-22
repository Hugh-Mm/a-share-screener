"""第 1 步：静水回踩、压舱石的每日净值（需要 best_grid.py 的缓存）"""
from c_common import *
import best_grid as b
from factor_portfolio import simulate
K=pd.read_pickle(b.CACHE);D=K["D"];s0=D["start_i"];dates=D["dates"];n=len(dates)
J=K["filt"]&(K["rp"]<=.10)
for k in b.COND:
    if k!="60线":J=J&K["comp"][k]
np.savez_compressed(S+"c_js_sig.npz",J=J);sa.G.update(D);sa.G["JS"]=J;sa.TP,sa.HOLD=.25,60
o=many(["JS"])
wk=[i for i in range(s0-1,n-1) if D["is_last"][i]];U=K["univ"]&~K["lossy"];TN=K["turn"][120];an=[]
for off in range(4):
    r=wk[off::4];s=pd.DataFrame(np.where(U[r],-TN[r],np.nan)).rank(axis=1,pct=True);an.append(np.asarray(simulate(D["O"],D["C"],D["H"],D["lim"],s,r,3,3,D["bc"],s0)[0]))
pd.to_pickle(dict(dates=dates[s0:],codes=list(K["codes"]),JS=o["JS"],AN=np.array(an)),S+"c1.pkl");print("c1 ok")
