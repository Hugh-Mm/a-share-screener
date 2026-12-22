"""2 万元账户测试第 2 步：和纸上账户同样的规则，加最低佣金、只买主板、买不起换下一只。结果见 reports/small_2w.md"""
import sys,time;ROOT=__import__("pathlib").Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/"scripts"),str(ROOT)]
import numpy as np,pandas as pd,multiprocessing as mp
from anchor_vs_js import stats
S=__import__("os").environ["COMBO_CACHE"]+"/";G=pd.read_pickle(S+"s0.pkl")
O,C,H,F,lim,codes,d,s0,SIG=G["O"],G["C"],G["H"],G["F"],G["lim"],G["codes"],G["dates"],G["s0"],G["sig"];n=len(d)
star=np.array([c.startswith(("sh688","sh689")) for c in codes]);gem=np.array([c.startswith(("sz300","sz301","sz302")) for c in codes]);main=~star&~gem
CM,ST,SL=.00025,.0005,.001
RULE={"JS":dict(src="JS",slots=5,tp=.25,maxd=60),"DL":dict(src="DL",slots=5,tp=None,maxd=10,rnd=1),"AN":dict(src="AN",slots=3),"A":dict(src="A",slots=5,tp=.2,maxd=60),"B":dict(src="B",slots=5,tp=.2,maxd=60),"C":dict(src="C",slots=5,tp=.2,maxd=60)}
def run(a):
    parts,cap,o,seed=a                              # parts: [(规则名, 只数)]；o: minfee, main, afford
    rng=np.random.default_rng(seed);mf=o.get("minfee",0);fee=lambda x:max(x*CM,mf);wk=set(G["wk"][seed%4::4])
    P=[dict(RULE[k],slots=s,cash=cap/len(parts),pos={},sell=set(),buy=[]) for k,s in parts];cv=np.empty(n-s0);costs=0.;nb=0;miss=0;noafford=0;expo=0.
    val=lambda p,j,t,px:p[0]*px[t,j]/p[3]            # 股数 × 后复权价 ÷ 买入时因子 = 含分红再投入的市值
    eqs=lambda q,t:q["cash"]+sum(val(p,j,t,C) for j,p in q["pos"].items())
    last=s0
    for t in range(s0-1,n):
        if t>=s0:
            for q in P:
                pe=eqs(q,t-1)
                for j in list(q["sell"]):
                    if not np.isfinite(O[t,j]) or H[t,j]<=C[t-1,j]*(1-lim[j]+.003):continue
                    p=q["pos"].pop(j);x=val(p,j,t,O)*(1-SL);f=fee(x)+x*ST;q["cash"]+=x-f;costs+=f;q["sell"].discard(j)
                for j in q["buy"]:
                    if len(q["pos"])>=q["slots"]:break
                    if j in q["pos"] or not np.isfinite(O[t,j]) or O[t,j]>=C[t-1,j]*(1+lim[j]-.003):continue
                    px=O[t,j]/F[t,j]*(1+SL);per=min(pe/q["slots"],q["cash"]);per-=max(per*CM,mf);sh=int(per/px//100*100)
                    if sh<(200 if star[j] else 100):miss+=1;continue
                    x=sh*px;f=fee(x);q["cash"]-=x+f;costs+=f;nb+=1;q["pos"][j]=[sh,O[t,j],t,F[t,j]]
                q["buy"]=[]
            e=[eqs(q,t) for q in P];cv[t-s0]=sum(e);expo+=1-sum(q["cash"] for q in P)/sum(e)
            if len(P)>1 and t-last>=244:             # 一年拉平一次，只转现金
                last=t;g=np.array(e)-sum(e)/len(e);give=np.array([min(max(x,0),q["cash"]) for x,q in zip(g,P)]);need=np.maximum(-g,0)
                am=min(give.sum(),need.sum())
                if am>1:
                    for q,x,y in zip(P,give,need):q["cash"]+=am*(y/need.sum()-x/give.sum())
        if t+1>=n:break
        for q in P:
            pe=eqs(q,max(t,s0-1)) if t>=s0 else q["cash"];per=pe/q["slots"]
            ok=lambda j:(not o.get("main") or main[j]) and (not o.get("afford") or C[t,j]/F[t,j]*(200 if star[j] else 100)*1.012+mf<=per)
            if q["src"]=="AN":
                if t not in wk and not(t==s0-1):continue
                r=G["AN"].get(t)
                if r is None:continue
                if o.get("main") and not o.get("live"):r=r[main[r]]
                k9=set(r[:9]);q["sell"]|={j for j in q["pos"] if j not in k9}
                fr=q["slots"]-(len(q["pos"])-len(q["sell"]));c=[j for j in r if j not in q["pos"] and ok(j)] if o.get("afford") and not o.get("live") else [j for j in r[:3] if j not in q["pos"] and ok(j)]
                q["buy"]=c[:max(fr,0)];continue
            if t<s0:continue
            for j,p in q["pos"].items():
                if (q["tp"] and C[t,j]/p[1]-1>=q["tp"]) or t-p[2]>=q["maxd"]-1:q["sell"].add(j)
            fr=q["slots"]-(len(q["pos"])-len(q["sell"]))
            if fr<=0:continue
            if q["src"]=="DL":
                if t not in G["DL"] or len(q["pos"])>len(q["sell"]):continue
                q["buy"]=[j for j in (G["DL"][t][:20] if o.get("live") else G["DL"][t]) if ok(j) and j not in q["pos"]][:20];continue      # 后面的是替补
            c=[j for j in SIG[q["src"]].get(t,()) if j not in q["pos"]];z=[j for j in c if ok(j)];noafford+=len(c)-len(z)
            if z:q["buy"]=list(rng.permutation(z))[:fr]
    y=(n-s0)/242.8;z=stats(pd.Series(cv,index=d[s0:]));z.update(nb=nb/y,miss=miss/y,cost=costs/y/cv.mean(),expo=expo/(n-s0),end=cv[-1]);return z
if __name__=="__main__":
    big={};nai={};real=dict(minfee=5,main=1,afford=1);W=1e4;J=[]
    real["live"]=1;big["live"]=1
    base={k:[(k,r["slots"])] for k,r in RULE.items()}
    for k,p in base.items():J+=[(f"{k} | 100万",p,100*W,big),(f"{k} | 2万",p,2*W,real)]
    J+=[("组合 5+5+3 | 100万",[("JS",5),("DL",5),("AN",3)],100*W,big)]
    for a,b,c in((5,5,3),(3,3,2),(2,2,2)):J+=[(f"组合 {a}+{b}+{c} | 2万",[("JS",a),("DL",b),("AN",c)],2*W,real)]
    J+=[("组合 3+3+2 | 2万，免最低 5 元",[("JS",3),("DL",3),("AN",2)],2*W,{**real,"minfee":0})]
    t0=time.time();N=120
    with mp.get_context("fork").Pool(4) as pool:
        for lab,p,cap,o in J:
            nn=4 if all(k in("DL","AN") for k,_ in p) else N
            q=pd.DataFrame(pool.map(run,[(p,cap,o,i) for i in range(nn)],chunksize=2));z=q.median()
            print(f"{lab} | 年化{z.cagr:+.1%} 训{z.train:+.1%} 验{z.valid:+.1%} 回撤{z.mdd:.0%} 仓位{z.expo:.0%} 年买{z.nb:.0f}笔 手续费占{z.cost:.2%}/年 买不起{z.miss:.0f}次/年 期末{z.end/cap:.1f}倍",flush=True)
    print(f"{time.time()-t0:.0f}s")
