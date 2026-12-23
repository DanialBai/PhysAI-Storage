"""E15 uses E11 site folds, prices, forecasts and random training draws under each contract."""
import argparse
import ctypes
import functools
import multiprocessing
import os
from pathlib import Path
import numpy as np

import x32_score as previous
from x05_world import CRF, PRICES, T_YEARS

METHODS = ("specifications", "matched", "fast")
CURRENT = None
KERNEL = None

def native(path):
    dll = ctypes.CDLL(str(path.resolve()))
    D, I = previous.F64, previous.I32
    dll.contract_plan.argtypes = [D,D,ctypes.c_double,ctypes.c_double]+[ctypes.c_int]*4+[ctypes.c_double]*2
    dll.contract_plan.restype = ctypes.c_int
    dll.contract_score.argtypes = [ctypes.c_int,ctypes.c_int,I,I]+[D]*8+[ctypes.c_double,D]
    dll.contract_score.restype = None
    return dll

def brute_first(quote, cap, level, slope, horizon, held, age, paid, price, share):
    # Independent small-horizon enumeration of cash flows, including zero assets/ties.
    def run(s, a):
        return max(0., quote[s]*(1-np.clip(level+slope*a,-1,1)))
    @functools.lru_cache(None)
    def visit(left, s, a, eligible):
        if not left:
            return 0., -1
        credit = share*price*CRF*cap[s]*min(left,max(0,10-a)) if s>=0 and eligible else 0.
        candidates=[]
        if s>=0:
            candidates.append((run(s,a)+visit(left-1,s,a+1,eligible)[0],-2))
        candidates.append((credit+visit(left-1,-1,0,False)[0],-1))
        for j in range(len(cap)):
            value=run(j,0)-price*CRF*cap[j]*min(10,left)+credit+visit(left-1,j,1,True)[0]
            candidates.append((value,j))
        return max(candidates,key=lambda pair:pair[0])
    return visit(horizon,held,age,paid)[1]

def oracle_tables(f, share):
    truth, cap = f["truth"], f["cap"]
    n, tmax, ns, ages=truth.shape
    assets=np.zeros((n,len(PRICES),tmax+1,ns,ages+1))
    empty=np.zeros((n,len(PRICES),tmax+1))
    original=np.zeros_like(empty)
    fee=np.array(PRICES)[:,None]*CRF*cap
    households=np.arange(n)
    for t in range(tmax-1,-1,-1):
        left=tmax-t
        buy=truth[:,None,t,:,0]-fee*min(10,left)+assets[:,:,t+1,:,1]
        empty[:,:,t]=np.maximum(buy.max(axis=2),empty[:,:,t+1])
        credit=share*fee[:,:,None]*np.clip(10-np.arange(ages),0,left)
        assets[:,:,t,:,:ages]=np.maximum(truth[:,None,t]+assets[:,:,t+1,:,1:],empty[:,:,t,None,None]+credit)
        initial_year=np.maximum(0,t-f["install"])
        original[:,:,t]=np.maximum(truth[households,t,f["initial"],initial_year][:,None]+original[:,:,t+1], empty[:,:,t])
    if share==0:
        np.testing.assert_allclose(assets,f["assets"],rtol=0,atol=1e-10)
        np.testing.assert_allclose(empty,f["empty"],rtol=0,atol=1e-10)
        for h,(s,start) in enumerate(zip(f["initial"],f["install"])):
            for t in range(start+1,tmax):
                np.testing.assert_allclose(original[h,:,t],assets[h,:,t,s,t-start],rtol=0,atol=1e-10)
    return assets,empty,original

def test_plan(dll):
    rng=np.random.default_rng(20261121)
    cap=np.array([3.5,7.,10.5,13.5])
    for j in range(180):
        q=rng.uniform(0,750,len(cap))
        if j%13==0: q[:]=0
        pars=(q,cap,rng.uniform(-.08,.25),rng.uniform(-.1,.25),int(rng.integers(1,5)),
              int(rng.integers(-1,4)),int(rng.choice([0,1,4,9,10,11])),int(rng.integers(2)),
              float(rng.choice(PRICES)),float(rng.choice([0,.5,1.])))
        expected=brute_first(*pars)
        actual=dll.contract_plan(*pars)
        if actual!=expected: raise AssertionError((j,expected,actual,pars[2:]))

def score_draw(d):
    f, fold, share, tab=CURRENT
    chosen=np.random.default_rng([20261114,fold,30,d]).choice(f["pool"],30,replace=False)
    levels,_,_=previous.coefficients(f["stats"][chosen].sum(axis=0),f["all_install"][chosen].min(),f["sources"])
    n=len(f["ev"])
    beta=np.empty((n,3,T_YEARS))
    beta[:,0]=f["sheet"][:,None]
    beta[:,1]=f["sources"][0]
    beta[:,2]=f["sources"][1]
    result=np.empty((n,len(PRICES),3,5))
    KERNEL.contract_score(n,3,f["install"],f["initial"],f["cap"],f["quote"],f["truth"],*tab,levels,beta,share,result)
    if not np.isfinite(result).all() or result[...,4].max()>1e-5 or (result[...,3]>result[...,2]).any():
        raise ValueError("Invalid policy state or scoring")
    return result

def main():
    global KERNEL,CURRENT
    a=argparse.ArgumentParser()
    a.add_argument("root",type=Path); a.add_argument("out",type=Path)
    a.add_argument("world",choices=["base","flat"]); a.add_argument("share",type=float,choices=[0,.5,1])
    a.add_argument("kernel",type=Path); a.add_argument("--jobs",type=int,default=8)
    args=a.parse_args()
    KERNEL=native(args.kernel)
    test_plan(KERNEL)
    with np.load(args.root/"prepared"/(args.world+".npz"),allow_pickle=False) as bundle:
        data=dict(bundle)
    sites=np.empty((len(data["install"]),len(PRICES),3,5))
    for fold in range(3):
        f=previous.make_fold(data,"battery",fold)
        tab=oracle_tables(f,args.share)
        CURRENT=f,fold,args.share,tab
        total=np.zeros((len(f["ev"]),len(PRICES),3,5))
        with multiprocessing.get_context("fork").Pool(args.jobs) as pool:
            for item in pool.imap(score_draw, range(200), chunksize=2): total+=item
        if args.share==0:
            reference=np.zeros_like(total)
            for start in range(0,200,10):
                block=args.root/"blocks"/args.world/"battery"/f"f{fold}-n30-d{start}-{start+10}.npz"
                with np.load(block) as b:
                    np.testing.assert_array_equal(f["ev"],b["rows"])
                    reference+=b["site"][:,:,[2,4,6]]
            np.testing.assert_allclose(total/200,reference/200,rtol=1e-12,atol=1e-8)
        sites[f["ev"]]=total/200
        print(args.world,args.share,"verified fold",fold,flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    name=f"{args.world}_r{args.share:g}.npz"
    temp=args.out/("."+name+f".{os.getpid()}.npz")
    np.savez_compressed(temp,sites=sites,customer=data["customer"],install=data["install"])
    os.replace(temp,args.out/name)

if __name__=="__main__": main()
