"""Trend / momentum rotation test. Rules are in PLAN.md. Run fetch.py first, then this.
   python trend.py        -> tables, checks, today's holdings   (about a minute)"""
import pathlib, sys, datetime as dt, numpy as np, pandas as pd
D=pathlib.Path(__file__).parent/"data"
def rd(t): return pd.read_csv(D/f"{t}.csv",index_col=0,parse_dates=True)
R=["SPY","EFA","IEF","GLD","DBC"]; COST=dict(SPY=5e-4,EFA=5e-4,IEF=5e-4,GLD=5e-4,AGG=5e-4,CASH=5e-4,DBC=1e-3)
SPLIT=pd.Timestamp("2020-12-31"); LAST=pd.Timestamp("2026-12-21")   # last complete session

def splice(new,old,cal,fee=0.0):
    """Daily returns of `new`, with `old` (less a yearly fee) before `new` existed."""
    a=rd(new)["adj"].reindex(cal).ffill().pct_change(fill_method=None)
    b=rd(old)["adj"].reindex(cal).ffill().pct_change(fill_method=None)-fee/252
    return a.where(a.notna(),b)
def cash_ret(cal,fee=0.001):
    y=(rd("_IRX")["close"]/100).reindex(cal,method="ffill")
    y=y/(1-y*91/360)*365/360                                  # discount rate -> simple yield
    days=pd.Series(cal,cal).diff().dt.days
    return (y.shift(1)-fee)*days/365                          # yesterday's yield, never today's
def panel(start="2002-07-31"):
    cal=rd("SPY").index; cal=cal[(cal>=start)&(cal<=LAST)]
    r=pd.DataFrame({"SPY":rd("SPY")["adj"].reindex(cal).pct_change(),"EFA":rd("EFA")["adj"].reindex(cal).ffill().pct_change(),
      "IEF":rd("IEF")["adj"].reindex(cal).ffill().pct_change(),"GLD":splice("GLD","GC_F",cal,.004),
      "DBC":splice("DBC","PCRIX",cal),"AGG":splice("AGG","VBMFX",cal),"CASH":cash_ret(cal)}).iloc[1:]
    assert not r.isna().any().any(), r.isna().sum()
    return r

def sig_dates(cal,k):
    g=pd.Series(cal,cal).groupby(cal.to_period("M"))
    d=g.apply(lambda s:s.iloc[-1] if k=="last" else s.iloc[min(k,len(s))-1])
    if k=="last" and cal[-1]==LAST: d=d.iloc[:-1]            # unfinished month has no last day yet
    return pd.DatetimeIndex(d.values)

def weights(P,k):
    S=P.loc[sig_dates(P.index,k)]; ma=S.rolling(10).mean(); W={}
    m12=S/S.shift(12)-1; sc=((S/S.shift(3)-1)+(S/S.shift(6)-1)+m12)/3
    z=lambda: pd.DataFrame(0.0,index=S.index,columns=P.columns)
    ok=m12["SPY"].notna()
    w=z(); on=(S.SPY>ma.SPY); w.loc[on,"SPY"]=1; w.loc[~on,"CASH"]=1; W["V1 SPY>10mo"]=w[ok]
    if all(c in S for c in R):
        w=z()
        for a in R: on=S[a]>ma[a]; w.loc[on,a]+=.2; w.loc[~on,"CASH"]+=.2
        W["V2 GTAA5"]=w[ok]
    w=z(); on=m12.SPY>m12.CASH; f=m12.EFA>m12.SPY if "EFA" in S else on&False
    w.loc[on&~f,"SPY"]=1; w.loc[on&f,"EFA"]=1; w.loc[~on,"AGG"]=1; W["V3 dual mom"]=w[ok]
    if all(c in S for c in R):
        rk=sc[R].rank(axis=1,ascending=False,method="first")
        for nm,n in (("V4 top2",2),("V5 top1",1)):
            w=z()
            for a in R:
                p=rk[a]<=n; g=sc[a]>sc.CASH
                w.loc[p&g,a]+=1/n; w.loc[p&~g,"CASH"]+=1/n
            W[nm]=w[ok]
        w=z(); w[R]=.2; W["fixed 20% each"]=w[ok]
        w=z(); w["SPY"],w["IEF"]=.6,.4; W["60/40"]=w[ok]
    return W

def run(r,w,lag=1,mult=1.0):
    """Fill at the close `lag` days after the signal; the new weights earn from the day after that."""
    cal=r.index; pos=cal.get_indexer(w.index)+lag; tgt={p:v for p,v in zip(pos,w.values) if p<len(cal)}
    X=r[w.columns].values; c=np.array([COST[a] for a in w.columns])*mult
    h=None; out=np.full(len(cal),np.nan); n=np.zeros(len(cal)); to=np.zeros(len(cal))
    for i in range(len(cal)):
        g=1.0
        if h is not None: x=h*(1+X[i]); g=x.sum(); h=x/g
        if i in tgt:
            old=np.zeros(len(c)) if h is None else h; dl=np.abs(tgt[i]-old)
            fee=(dl*c).sum(); g*=1-fee; n[i]=(dl>1e-3).sum(); to[i]=dl.sum()/2; first=h is None; h=tgt[i].copy()
            if first: continue
        if h is not None: out[i]=g-1
    return pd.DataFrame({"r":out,"n":n,"to":to},index=cal).dropna()

def stats(x,cash):
    r=x.r; yrs=len(r)/252; ex=r-cash.reindex(r.index); eq=(1+r).cumprod(); yr=(1+r).groupby(r.index.year).prod()-1
    full=yr[(r.groupby(r.index.year).size()>200)]
    dd=eq/np.maximum(eq.cummax(),1)-1
    return dict(cagr=eq.iloc[-1]**(1/yrs)-1,vol=r.std()*252**.5,sharpe=ex.mean()/r.std()*252**.5,maxdd=dd.min(),
                worst=full.min(),wy=full.idxmin(),orders=x.n.sum()/yrs,turn=x.to.sum()/yrs)
def boot(a,b=None,n=4000,L=12,seed=7):
    """95% range of yearly growth (or of the paired gap a-b), circular 12-month blocks."""
    m=lambda s:np.log1p(s).groupby(s.index.to_period("M")).sum().values
    A=m(a); B=None if b is None else m(b.reindex(a.index)); T=len(A); g=np.random.default_rng(seed)
    st=g.integers(0,T,(n,T//L+1)); ix=((st[:,:,None]+np.arange(L))%T).reshape(n,-1)[:,:T]
    f=lambda v:np.expm1(v[ix].mean(1)*12)
    z=f(A)-(0 if B is None else f(B)); return np.percentile(z,[2.5,97.5])
def after_tax(r,rate,ltr=.15,kind="st"):
    """st: every year's gain taxed at the short-term rate, losses carried. hold: 1.6% dividends taxed yearly, gain at the end."""
    v=1.0; cf=0.0; basis=1.0
    for y,s in r.groupby(r.index.year):
        g=(1+s).prod()-1
        if kind=="st":
            p=v*g+cf
            v=v*(1+g)-max(p,0)*rate; cf=min(p,0)
        else:
            d=v*.016*len(s)/252; v=v*(1+g)-d*ltr; basis+=d*(1-ltr)
    if kind!="st": v-=max(v-basis,0)*ltr
    return v**(252/len(r))-1

def main():
    pd.set_option("display.width",220); r=panel(); P=(1+r).cumprod(); cash=r.CASH
    P=pd.concat([pd.DataFrame(1.0,index=[pd.Timestamp("2002-07-31")],columns=P.columns),P])
    print("== data checks")
    for t in ("SPY","EFA","IEF","AGG","DBC"):
        d=rd(t); own=((d.close+d["div"])/d.close.shift()-1); a=d.adj.pct_change()
        print(t,"own total return vs Yahoo adjusted, %/yr:",round((np.log1p(own).mean()-np.log1p(a).mean())*25200,3),"largest day gap",round((own-a).abs().max()*1e4,1),"bp; biggest calendar gap",d.index.to_series().diff().dt.days.max(),"days")
    y=rd("SPY").adj.groupby(lambda i:i.year).last().pct_change(); print("SPY years",{k:round(y[k]*100,1) for k in (2008,2020,2022,2023,2024,2025)})
    a=rd("BIL").adj.pct_change(); b=cash_ret(a.index); print("T-bill model vs BIL %/yr",round(b[1:].mean()*25200,2),round(a[1:].mean()*25200,2))
    for n,o in (("GLD","GC_F"),("DBC","PCRIX"),("AGG","VBMFX")):
        x=pd.concat([rd(n).adj,rd(o).adj],axis=1,sort=True).dropna().loc[:"2010"]; m=x.resample("ME").last().pct_change().dropna()
        print(n,"vs",o,"overlap to 2010: monthly corr",round(m.corr().iloc[0,1],3),"%/yr",(m.mean()*1200).round(1).tolist())
    ks=["last"]+list(range(1,22)); res={}
    for k in ks:
        for nm,w in weights(P,k).items(): res[k,nm]=run(r,w)
    st=min(v.index[0] for (k,_),v in res.items() if k=="last"); spy=pd.DataFrame({"r":r.SPY[st:],"n":0,"to":0}); tb=pd.DataFrame({"r":cash[st:],"n":0,"to":0})
    names=list(weights(P,"last")); V=names[:5]
    per={"DEV to 2020":(st,SPLIT),"TEST 2021 on":(SPLIT+pd.Timedelta(days=1),LAST),"ALL":(st,LAST)}
    dv={v:np.mean([stats(res[k,v][:SPLIT],cash)["sharpe"] for k in ks]) for v in V}
    pick=max(dv,key=dv.get); print("\n== choice on DEV only, mean Sharpe over rebalance days:",{k:round(x,3) for k,x in dv.items()},"->",pick)
    for p,(a,b) in per.items():
        rows=[]
        for nm in names+["SPY held","T-bills"]:
            x=(spy if nm=="SPY held" else tb if nm=="T-bills" else res["last",nm])[a:b]; s=stats(x,cash); lo,hi=boot(x.r)
            sb=spy.r[a:b]; row=dict(name=nm,**{q:round(s[q]*100,1) for q in("cagr","vol")},sharpe=round(s["sharpe"],2),maxdd=round(s["maxdd"]*100,1),
              worst=f"{s['worst']*100:.1f} ({s['wy']})",orders=round(s["orders"],1),turn=round(s["turn"],1),ci=f"{lo*100:.1f}..{hi*100:.1f}")
            if nm not in("SPY held","T-bills"):
                l2,h2=boot(x.r,sb); row["gap vs SPY"]=f"{(s['cagr']-stats(spy[a:b],cash)['cagr'])*100:+.1f} [{l2*100:.1f},{h2*100:.1f}]"
            row["$1000/yr"]=round(1000*s["cagr"]); row["aftertax"]=round(1000*after_tax(x.r,.24,kind="hold" if nm=="SPY held" else "st"))
            rows.append(row)
        print(f"\n== {p}: {spy[a:b].index[0].date()} to {spy[a:b].index[-1].date()}"); print(pd.DataFrame(rows).set_index("name").to_string())
        q=[]
        for nm in names:
            c=np.array([stats(res[k,nm][a:b],cash)["cagr"]*100 for k in ks]); s=np.array([stats(res[k,nm][a:b],cash)["sharpe"] for k in ks]); m=np.array([stats(res[k,nm][a:b],cash)["maxdd"]*100 for k in ks])
            sc=np.array([stats(spy[res[k,nm][a:b].index[0]:b],cash)["cagr"]*100 for k in ks])
            q.append([nm,*np.round([c.min(),np.median(c),c.max(),np.median(s),s.min(),s.max(),m.min(),m.max()],2),int((c>sc).sum())])
        print("   across 22 rebalance days:"); print(pd.DataFrame(q,columns=["name","cagr min","med","max","sharpe med","min","max","dd worst","dd best","days beating SPY"]).set_index("name").to_string())
    print("\n== ALL period, stress (last-day): CAGR% / Sharpe")
    W=weights(P,"last")
    for nm in V: print(nm,*[f"{lab} {s['cagr']*100:.1f}/{s['sharpe']:.2f}" for lab,s in (("base",stats(res['last',nm],cash)),("fill +1 day",stats(run(r,W[nm],2),cash)),("2x cost",stats(run(r,W[nm],1,2),cash)))],sep=" | ")
    print("\n== calendar years %, last-day"); Y=pd.DataFrame({n:(1+(spy.r if n=="SPY held" else res['last',n].r)).groupby(lambda i:i.year).prod()-1 for n in V+["fixed 20% each","SPY held"]}); print((Y*100).round(1).to_string())
    x=res["last",pick]; print("\nchosen vs fixed 20% each, gap CI all:",np.round(boot(x.r,res['last','fixed 20% each'].r)*100,1),"test:",np.round(boot(x.r[SPLIT:],res['last','fixed 20% each'].r[SPLIT:])*100,1))
    # longer history on index funds: not part of the choice
    print("\n== index funds, earlier history")
    cal=rd("VFINX").index; irx=cash_ret(cal)
    for nm,cols,s0 in (("V1 SPY>10mo",{"SPY":"VFINX","AGG":"VBMFX"},"1986-12-11"),("V3 dual mom",{"SPY":"VFINX","EFA":"VGTSX","AGG":"VBMFX"},"1996-04-29")):
        c=cal[(cal>=s0)&(cal<=LAST)]; rr=pd.DataFrame({a:rd(f).adj.reindex(c).ffill().pct_change() for a,f in cols.items()}); rr["CASH"]=irx.reindex(c); rr=rr.iloc[1:]
        PP=(1+rr).cumprod()
        for e in ("2003-07-31",str(LAST.date())):
            z=[(run(rr,weights(PP,k)[nm])[:e],k) for k in ks]; s=stats(z[0][0],irx); b=pd.DataFrame({"r":rr.SPY[z[0][0].index[0]:e],"n":0,"to":0}); sb=stats(b,irx)
            c_=[stats(q,irx)["cagr"]*100 for q,_ in z]; print(nm,z[0][0].index[0].date(),"to",e,{q:round(s[q],3) for q in("cagr","vol","sharpe","maxdd")},"days-of-month CAGR",round(min(c_),1),round(np.median(c_),1),round(max(c_),1),"| index fund",{q:round(sb[q],3) for q in("cagr","vol","sharpe","maxdd")})
    print("\n== holdings: latest month-end signal"); 
    for nm in V:
        w=W[nm].iloc[-1]; w2=weights(P,21)[nm].iloc[-1]
        print(nm,W[nm].index[-1].date(),dict(w[w>0]),"| if signalled at",P.index[-1].date(),dict(w2[w2>0]))
    S=P.loc[sig_dates(P.index,"last")]; print("price / 10-mo average -1, %:",((S/S.rolling(10).mean()-1).iloc[-1]*100).round(1).to_dict()); print("12-mo return %:",((S/S.shift(12)-1).iloc[-1]*100).round(1).to_dict())
    print("\n== after-the-fact diagnostics (not in PLAN.md, not used to choose)")
    cut=pd.Timestamp("2015-06-30"); same=all(np.allclose(w.values,W[n].loc[:cut].values) for n,w in weights(P.loc[:cut],"last").items()); print("weights unchanged when the future is deleted:",same)
    w=W["V1 SPY>10mo"].copy(); w.index=r.index[r.index.get_indexer(w.index)+1]; h=w.reindex(r.index).ffill().shift(1).dropna()
    print("V1 rebuilt a second way, no costs, CAGR %:",round((((h*r[h.columns]).sum(axis=1,min_count=1).loc[h.index]+1).prod()**(252/len(h))-1)*100,2),"engine:",round(stats(run(r,W["V1 SPY>10mo"],1,0),cash)["cagr"]*100,2))
    for nm in V:
        x=res["last",nm].r; no=lambda q:q[(q.index>SPLIT)&(q.index.year!=2025)]; f=lambda q:round(((1+q).prod()**(252/len(q))-1)*100,1)
        k=spy.r.std()/x.std(); mix=spy.r/k+cash[st:]*(1-1/k); print(f"{nm}: TEST without 2025 {f(no(x))} vs SPY {f(no(spy.r))} | ALL: {f(x)} vs same-volatility SPY+T-bill mix ({100/k:.0f}% SPY) {f(mix)}, gap range {np.round(boot(x,mix)*100,1)}")
    print("V5 holdings 2025-26:",[(str(d.date()),w.idxmax()) for d,w in W["V5 top1"].loc["2024-12":].iterrows()])
if __name__=="__main__": main()
