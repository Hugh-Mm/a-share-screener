"""第 4 步：组合比较，结果见 reports/review_20261223.md"""
import sys;ROOT=__import__("pathlib").Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/"scripts"),str(ROOT)]
import numpy as np,pandas as pd,small_account as sa
from anchor_vs_js import stats
S=__import__("os").environ["COMBO_CACHE"]+"/"
c1,c2,c3=[pd.read_pickle(S+f"c{i}.pkl") for i in(1,2,3)];d=c1["dates"];assert (d==c2["dates"]).all() and (d==c3["dates"]).all()
n=len(d);R=lambda c:np.r_[0,c[1:]/c[:-1]-1]
ix=pd.read_parquet(str(ROOT)+"/data/meta/index.parquet");ix.index=pd.to_datetime(ix.date);cl=ix.close.astype(float);gap=(ix.open.astype(float)/cl.shift(1)-1).reindex(d).fillna(0).values;intr=(cl/ix.open.astype(float)-1).reindex(d).fillna(0).values
js,jx=c1["JS"][0],c1["JS"][2];an=c1["AN"];dl=c2["c"];o=c3["o"];rd=R(dl)
def pos(rd,ep):
    inn=np.zeros(n,bool);chg=np.abs(rd)>1e-9
    for i,t in enumerate(ep):
        e=min(t+10,n-1)
        while e+1<n and chg[e+1] and (i+1>=len(ep) or e<ep[i+1]):e+=1
        inn[t+1:e+1]=True
    assert (chg&~inn).sum()<=12,(chg&~inn).sum()
    return inn,inn&~np.r_[False,inn[:-1]],~inn&np.r_[False,inn[:-1]]
ep=[t for t,_ in c2["eps"]];inn,ent,aft=pos(rd,ep)
print("独立思考持仓天数占",round(inn.mean(),2),"进出",ent.sum(),"次")
def mixr(rs,ws,monthly=True):                       # 每月再平衡，调仓成本按 0.15% 单边
    mo=np.r_[True,d.month[1:]!=d.month[:-1]];ws=np.array(ws);v=ws.copy();out=np.empty(n);p=1.
    for i in range(n):
        if mo[i] and i:
            T=v.sum();c=np.abs(v-T*ws).sum()*.0015;v=ws*(T-c)
        v=v*(1+np.array([r[i] for r in rs]));out[i]=v.sum()
    return out
def switch(base,w=1.0,z=None):                            # 恐慌时把 w 的资金切到独立思考，其余时间拿 base；进出各付一次成本
    rd_,inn_,ent_,aft_=z or (rd,inn,ent,aft)
    r=np.where(inn_,w*rd_+(1-w)*base,base)
    r=r+np.where(ent_,w*(gap-.0015),0)+np.where(aft_,w*(-gap-.0015),0)
    return np.cumprod(1+r)
def fill(c,x,base):                                # 闲置资金买 base，仓位变化付单边成本
    e=np.r_[0,x[:-1]];idle=1-e;ch=np.abs(np.r_[0,np.diff(idle)]);return np.cumprod(1+R(c)+idle*base-ch*.0015)
def P(cs):
    q=pd.DataFrame([dict(**stats(pd.Series(c,index=d)),y=(pd.Series(c,index=d).pct_change(244)<0).sum()/(n-244)) for c in cs]);return q
def show(l,cs):
    q=P(cs);z=q.median();Y=pd.DataFrame([sa.yearly(np.asarray(c),d) for c in cs]).median()
    print(f"{l} | {z.cagr:+.1%} | {z.train:+.1%} / {z.valid:+.1%} | {z.mdd:.0%} | {z.sharpe:.2f} | 最差年 {z.worst:+.0%} | 任意持有一年亏钱 {z.y:.0%} | "+" ".join(f"{str(a)[2:]}:{b:+.0%}" for a,b in Y.items()));return z
N=100;An=[an[i%4] for i in range(N)];ra=[R(x) for x in An];rj=[R(x) for x in js];rA=[R(x) for x in o["A"][0]];rB=[R(x) for x in o["B"][0]];rC=[R(x) for x in o["C"][0]]
print("== 单个策略");show("静水回踩",js);show("独立思考",[dl]);show("压舱石（4 个起始周）",An);[show(k,o[k][0]) for k in"ABC"]
print("== 叠在一个策略里")
for k in o:
    if k not in "ABC":show(f"{k}（年信号{c3['n'].get(k,c3['n']['合并信号 静水∪A∪B']):.0f}，平均仓位{o[k][2].mean():.0%}）",o[k][0])
print("== 几个策略一起跑")
T={}
T["三主策略等权"]=[mixr([a,rd,b],[1/3]*3) for a,b in zip(rj,ra)]
T["三主策略 + A 等权"]=[mixr([a,rd,b,c],[1/4]*4) for a,b,c in zip(rj,ra,rA)]
T["六个等权"]=[mixr([a,rd,b,c,e,f],[1/6]*6) for a,b,c,e,f in zip(rj,ra,rA,rB,rC)]
T["平时压舱石，恐慌时全部切独立思考"]=[switch(b) for b in ra]
T["平时压舱石，恐慌时切一半"]=[switch(b,.5) for b in ra]
hb=[R(mixr([a,b],[.5,.5])) for a,b in zip(rj,ra)]
T["平时静水+压舱石各半，恐慌时全部切独立思考"]=[switch(b) for b in hb]
T["平时静水+压舱石各半，恐慌时切一半"]=[switch(b,.5) for b in hb]
T["静水+压舱石各半（不加独立思考）"]=[np.cumprod(1+b) for b in hb]
T["A，空出来的钱买压舱石"]=[fill(c,x,b) for c,x,b in zip(o["A"][0],o["A"][2],ra)]
fa=[R(x) for x in T["A，空出来的钱买压舱石"]]
T["A（闲钱买压舱石）+静水+压舱石，恐慌时切一半"]=[switch(R(mixr([x,a,b],[1/3]*3)),.5) for x,a,b in zip(fa,rj,ra)]
for k,v in T.items():show(k,v)
print("== 月收益相关性（中位的一次）")
m=pd.DataFrame({k:pd.Series(np.cumprod(1+r),index=d).resample("ME").last().pct_change() for k,r in {"静水":rj[0],"独立":rd,"压舱":ra[0],"A":rA[0],"B":rB[0],"C":rC[0]}.items()});print(m.corr().round(2).to_string())
print("== 打对折：每个策略日均收益减去固定值，使单策略年化减半")
def cut(r):
    g=np.log1p(r).mean();return np.exp(np.log1p(r)-g+np.log((np.exp(g*n/9.97)-1)*.5+1)/(n/9.97))-1
def cutd(r):                                       # 独立思考只在持仓日扣
    f=lambda k:np.prod(1+np.where(inn,r-k,r))**(1/9.97)-1;t=f(0)/2;lo,hi=0,.02
    for _ in range(50):
        k=(lo+hi)/2;lo,hi=(k,hi) if f(k)>t else (lo,k)
    return np.where(inn,r-lo,r)
rd0=rd;cj,ca,cA=[[cut(x) for x in v] for v in(rj,ra,rA)];rd=cutd(rd)
show("独立思考 对折",[np.cumprod(1+rd)]);show("压舱石 对折",[np.cumprod(1+x) for x in ca]);show("静水 对折",[np.cumprod(1+x) for x in cj])
show("三主策略等权 对折",[mixr([a,rd,b],[1/3]*3) for a,b in zip(cj,ca)])
show("平时静水+压舱石各半，恐慌切全部 对折",[switch(R(mixr([a,b],[.5,.5]))) for a,b in zip(cj,ca)])
show("平时静水+压舱石各半，恐慌切一半 对折",[switch(R(mixr([a,b],[.5,.5])),.5) for a,b in zip(cj,ca)])
rd=rd0
e=np.array([r for _,r in c2["eps"]]);print("== 独立思考 71 次里去掉最赚的 5 次：年化",f"{(np.prod(1+np.sort(e)[:-5]))**(1/9.97)-1:+.1%}","最赚 5 次",np.sort(e)[-5:].round(2),"最亏 5 次",np.sort(e)[:5].round(2))
# 恐慌窗口里 base 自己表现
b=np.array([np.prod(1+hb[0][inn&(np.arange(n)>=t+1)&(np.arange(n)<=t+10)])-1 for t in ep]);print("恐慌窗口里 静水+压舱石 平均",f"{b.mean():+.2%}","独立思考平均",f"{e.mean():+.2%}")

print("== 独立思考改成前 20 名里随机买 5 只（60 次）")
Z=[]
for c,e2 in pd.read_pickle(S+"c2r.pkl"):
    x=R(c.astype(float));Z.append((x,)+pos(x,[t for t,_ in e2]))
show("独立思考（随机版）",[np.cumprod(1+z[0]) for z in Z])
show("三主策略等权（随机版）",[mixr([rj[i],z[0],ra[i]],[1/3]*3) for i,z in enumerate(Z)])
for w in(1,.5):show(f"平时静水+压舱石各半，恐慌切 {w:.0%}（随机版）",[switch(hb[i],w,z) for i,z in enumerate(Z)])
show(f"平时压舱石，恐慌切 100%（随机版）",[switch(ra[i],1,z) for i,z in enumerate(Z)])
