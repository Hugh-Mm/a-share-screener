"""拆解 A/B/C 收益来源：卖法、成本、形态"""
import sys,time;ROOT=__import__("pathlib").Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/"scripts"),str(ROOT)]
import copy,multiprocessing as mp,numpy as np,pandas as pd,yaml
import backtest as bt
from legacy_abc import legacy,OLD
from screener import strategy,sources,abc_rules as R
np.seterr(all="ignore");t0=time.time()
cfg=yaml.safe_load(open(str(ROOT)+"/config.yaml"));old=legacy(copy.deepcopy(cfg))
ctx=bt.prepare(cfg,pd.Timestamp("2017-01-01"));w=ctx["w"];dates=ctx["dates"];codes=list(ctx["codes"]);s0=int(dates.searchsorted(pd.Timestamp("2017-01-01")))
kw=dict(names=ctx["names"],factor=ctx["factor"],idx_close=ctx["idx_close"],ind_rank=ctx["ind_rank"],rs_rank=ctx["rsr"],fund=ctx["fund"])
res=strategy.compute(w,cfg=old,**kw)
new=strategy.compute(w,cfg=cfg,**kw);formN={k:new["buy_"+k].fillna(False).values.astype(bool) for k in"ABC"};del new
F=R.factors(w,w["close"]/ctx["factor"].reindex(codes).values,ctx["fund"]);X=R.inputs(res,F,ctx["idx_close"])
filt=res["filt"].fillna(False).values.astype(bool)
lim=np.array([sources.limit_pct(c,ctx["names"].get(c,"")) for c in codes])
arr=(w["open"].values,w["high"].values,w["low"].values,w["close"].values,res["atr"].values,res["death"].values,res["wrsi"].values,res["rsi"].values)
O,CF=w["open"].values,w["close"].ffill().values
bc=cfg["backtest"];bc0={**bc,"commission":0,"slippage":0,"stamp_tax":0}
NEW={"take_profit":.2,"max_hold":59,"death_cross":False}
closes={j:w["close"].values[:,j] for j in range(len(codes))}
r1=pd.DataFrame(CF).pct_change().values;ew=np.nan_to_num(np.nanmean(np.where(filt,r1,np.nan),axis=1));cew=np.cumsum(np.log1p(ew))
bt.G.update(dates=dates,start_i=s0,O=O,C=CF,H=w["high"].values,lim=lim,bc=bc,slots=5,tp=.2,hold=60,X=X,filt=filt)
sig={k:res["buy_"+k].fillna(False).values.astype(bool) for k in"ABC"}
yrs=(dates[-1]-dates[s0]).days/365.25
def part1(k):
    ti,ji=np.nonzero(sig[k][s0:]);sg=[(t+s0,j,0) for t,j in zip(ti,ji)];out=[]
    for en,ex in(("旧卖法",OLD[k]["exit"]),("新卖法",NEW)):
        for cn,b in(("扣成本",bc),("不扣成本",bc0)):
            T=pd.DataFrame(bt.simulate_trades(sg,codes,arr,lim,ex,b,dates))
            z=[bt.portfolio(T,closes,dates,5,s0,"random",i) for i in range(12)]
            c=np.median([bt.stats_curve(a["equity"])["年化"] for a,_ in z]);n=np.mean([len(x) for _,x in z])/yrs
            out.append(f"{k} {en} {cn} 年化{c:+.1%} 每年买{n:.0f}笔 平均持有{T.hold.mean():.0f}天 每笔{T.ret.mean():+.2%} 胜率{(T.ret>0).mean():.0%}")
            if en=="旧卖法" and cn=="扣成本":
                e,j,x=T.exit_i.values,T.j.values,np.minimum(T.exit_i.values+20,len(dates)-1);ok=T.exit_i.values+20<len(dates)
                f=CF[x,j]/T.exit.values-1;m=np.exp(cew[x]-cew[e])-1
                T["f"],T["m"]=np.where(ok,f,np.nan),np.where(ok,m,np.nan)
                # 亏着卖出的，60 个交易日内（从买入算）收盘回到买入价之上的比例
                L=T[(T.ret<0)&(T.entry_i+60<len(dates))].sample(min(8000,(T.ret<0).sum()),random_state=0)
                bk=np.mean([CF[a:b+1,j].max()>=p if b>=a else False for a,b,j,p in zip(L.exit_i,L.entry_i+60,L.j,L.entry)])
                for rs,g in T.groupby("reason"):
                    d=g.groupby("exit_date")[["f","m"]].mean();out.append(f"   {k} {rs}: {len(g)/len(T):.0%} 每笔{g.ret.mean():+.1%} | 卖后20日 个股{g.f.mean():+.2%} 同期全市场{g.m.mean():+.2%} | 按天平均 {d.f.mean():+.2%} vs {d.m.mean():+.2%}")
                out.append(f"   {k} 亏着卖出的，之后（买入起60日内）又回到买入价之上：{bk:.0%}")
    return out
def job(a):
    lab,form,rule,runs=a
    bt.G["comp"]={};bt.form_of=lambda k,d=():form
    o,_,_=bt.job(("Z",(),rule,runs,False));return f"{lab}: 年化{o['cagr']:+.1%} 训{o['train']:+.1%} 验{o['valid']:+.1%} 回撤{o['mdd']:.0%} 仓位{o['expo']:.0%} 每年信号{o['n_year']:.0f}"
allp=filt;Jb=[("任意股票，无条件",allp,{},80),("任意股票 + 大盘强势",allp,{"market_ma":20},80)]
for k in"ABC":
    r=R.rule_of(cfg,k);nr={a:b for a,b in r.items() if a not in("order","top")}
    Jb+=[(f"{k} 不看形态，只用开仓条件和筛选（不排序）",allp,nr,80),(f"{k} 形态 + 开仓条件和筛选（不排序）",formN[k],nr,80),(f"{k} 不看形态 + 全部筛选排序",allp,r,80),(f"{k} 现行规则",formN[k],r,80)]
print(f"准备{time.time()-t0:.0f}s",flush=True)
with mp.get_context("fork").Pool(4) as p:
    a=p.map_async(part1,list("ABC"),chunksize=1);b=p.map_async(job,Jb,chunksize=1)
    for x in b.get():print(x,flush=True)
    for y in a.get():print("\n".join(y),flush=True)
mk=X["market"][20][s0:];e=ew[s0:]
print("全市场等权：强势次日年化",f"{np.exp(np.log1p(e[1:][mk[:-1]]).mean()*244)-1:+.1%}","波动",f"{e[1:][mk[:-1]].std()*244**.5:.0%}","弱势次日年化",f"{np.exp(np.log1p(e[1:][~mk[:-1]]).mean()*244)-1:+.1%}","波动",f"{e[1:][~mk[:-1]].std()*244**.5:.0%}")
print(f"{time.time()-t0:.0f}s")
