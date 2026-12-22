"""第 3 步：A/B/C 和各种叠加规则的每日净值（需要 abc_mix.py prep 的缓存，和 c1 同时或之后跑）"""
from c_common import *
import time,abc_mix as m
for _ in range(60):
    if os.path.exists(S+"c_js_sig.npz"):break
    time.sleep(2)
time.sleep(4);m.K.update(pd.read_pickle(m.CACHE));K=m.K;A=K["add"];s0=K["start_i"]
J=np.load(S+"c_js_sig.npz")["J"];assert J.shape==K["filt"].shape
a2=m.P_("低换手 70%","低 PB 70%")+(("排","波动小",10),);b1=m.D_("近期超卖或底背离","MACD柱拐头")+(("排","换手低",10),);c1=m.D_("突破箱体上沿")+m.P_("低换手 50%")+(("排","市值小",10),)
M={"A":m.mask("A",a2),"B":m.mask("B",b1),"C":m.mask("C",c1)}
st=K["mkt"][20][:,None]&(np.nan_to_num(K["ir"],nan=-1)>=.5)
M["叠1 静水信号+大盘强+板块强"]=J&st
M["叠2 A 形态+冷清便宜前30%+不亏损+大盘强+板块强"]=m.mask("A",())&A["三因子综合前 30%"]&A["近 4 季盈利"]&A["不连亏 2 季"]
M["叠3 再加业绩增长+低波动优先"]=(lambda X:X)(m.mask("A",m.P_("三因子综合前 30%","近 4 季盈利","不连亏 2 季","扣非同比增长")+(("排","波动小",10),)))
M["合并信号 静水∪A∪B"]=J|M["A"]|M["B"]
for x in M.values():x[:s0]=False
sa.G.update({k:K[k] for k in("O","C","H","lim","bc","start_i")},is_last=None,rank_n=None);M={'s_'+k:v for k,v in M.items()};sa.G.update(M);sa.TP,sa.HOLD=.20,60
o={k[2:]:v for k,v in many(list(M)).items()};o["合并信号 静水∪A∪B，10 只"]=many(["s_合并信号 静水∪A∪B"],10)["s_合并信号 静水∪A∪B"]
assert all(v[1]>1 for v in o.values()),{k:v[1] for k,v in o.items()}
pd.to_pickle(dict(dates=K["dates"][s0:],o=o,n={k[2:]:x.sum()/9.97 for k,x in M.items()},mk=K["mkt"][20][s0:]),S+"c3.pkl");print("c3 ok")
