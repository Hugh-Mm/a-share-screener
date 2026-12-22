"""公用：账户模拟（多返回每天的仓位）"""
import os,sys,inspect
ROOT=__import__("pathlib").Path(__file__).resolve().parents[2]
BASE=os.environ["COMBO_CACHE"]      # 缓存目录
ROOT=__import__("pathlib").Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/"scripts"),str(ROOT)]
import numpy as np,pandas as pd,multiprocessing as mp,small_account as sa
np.seterr(all="ignore");S=__import__("os").environ["COMBO_CACHE"]+"/"
src=inspect.getsource(sa.run_one);assert src.count("expo.mean()")==1
exec(src.replace("def run_one","def run_x").replace("expo.mean()","expo"),sa.__dict__)      # 返回每天的仓位
def runs(a):
    k,N,i=a;r=sa.run_x((k,N,i));return r[0].astype(np.float32),r[1],r[2].astype(np.float32)
def many(keys,N=5,n=100):
    o={}
    with mp.get_context("fork").Pool(2) as p:
        for k in keys:
            r=p.map(runs,[(k,N,i) for i in range(n)],chunksize=5);o[k]=(np.array([x[0] for x in r]),np.mean([x[1] for x in r])/9.97,np.array([x[2] for x in r]))
    return o
