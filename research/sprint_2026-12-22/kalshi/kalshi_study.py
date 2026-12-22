"""Kalshi structural edges, 2026-12-22. Read-only public GETs. Rerun in this order:
programs | books 1 | books 2.. | tapes | lip | lip2 | markets a | markets b | markets c "Economics+Health" |
markets d "Climate and Weather+World" | markets e "Financials+Companies" | quotes | longshots | sums
Rules for each variant are in PLAN.md. Raw pulls are cached in data/ and reused."""
import sys, json, time, os, gzip
import requests
HERE=os.path.dirname(os.path.abspath(__file__)); DATA=os.path.join(HERE,"data"); os.makedirs(DATA,exist_ok=True)
B="https://api.elections.kalshi.com/trade-api/v2"; S=requests.Session(); _last=[0.0]; GAP=0.25   # 4 requests a second
def get(path,**p):
    for k in range(6):
        w=GAP-(time.time()-_last[0])
        if w>0: time.sleep(w)
        _last[0]=time.time()
        try: r=S.get(B+path,params=p,timeout=30)
        except requests.RequestException: time.sleep(1+k); continue
        if r.status_code==200: return r.json()
        if r.status_code in(429,500,502,503): time.sleep(1.5*(k+1)); continue
        return {"_error":r.status_code,"_text":r.text[:200]}
    return {"_error":"retries"}
def pages(path,key,maxpages=1000,**p):
    out=[];c=None
    for _ in range(maxpages):
        q=dict(p); 
        if c:q["cursor"]=c
        r=get(path,**q)
        if "_error" in r: print("ERR",path,r); break
        out+=r.get(key,[]); c=r.get("cursor") or r.get("next_cursor")
        if not c: break
    return out
def save(n,o):
    with gzip.open(os.path.join(DATA,n+".json.gz"),"wt") as f: json.dump(o,f)
def load(n):
    with gzip.open(os.path.join(DATA,n+".json.gz"),"rt") as f: return json.load(f)
def pull_programs():
    save("programs",pages("/incentive_programs","incentive_programs",status="active",limit=1000))
if __name__=="__main__" and sys.argv[1]=="programs":
    pull_programs(); print(len(load("programs")))

# ---- pulls -------------------------------------------------------------------------------------
import datetime as dt
from collections import defaultdict, Counter
def ts(s): return dt.datetime.fromisoformat(s.replace("Z","+00:00")).timestamp()
def fl(x):
    try: return float(x)
    except (TypeError,ValueError): return None
def pull_books(tag):
    """Every active liquidity-programme market: quote record plus full book."""
    L=[x for x in load("programs") if x["incentive_type"]=="liquidity"]; T=sorted({x["market_ticker"] for x in L})
    mk={};bk={}
    for i in range(0,len(T),100):
        t=T[i:i+100]
        r=get("/markets/orderbooks",tickers=t)
        if "_error" in r and i==0: print("books",r)
        for b in r.get("orderbooks",[]): bk[b["ticker"]]=b.get("orderbook_fp") or b.get("orderbook")
        if tag=="1":
            for m in get("/markets",tickers=",".join(t),limit=100).get("markets",[]):
                mk[m["ticker"]]={k:m.get(k) for k in("ticker","event_ticker","title","yes_sub_title","close_time","expected_expiration_time","volume_24h_fp","volume_fp","open_interest_fp","yes_bid_dollars","yes_ask_dollars","can_close_early","price_level_structure","status","liquidity_dollars")}
    save("books"+tag,{"t":time.time(),"books":bk,"markets":mk}); print(tag,len(bk),len(mk))
if __name__=="__main__" and sys.argv[1]=="books": pull_books(sys.argv[2])

def share(levels,price,q,target=1000.,disc=.5):
    """Our share of one side's score under the published rule if q contracts are added at `price`
    (levels: [(price,size)], bids). 0 if the side misses the target size even with us."""
    lv=defaultdict(float)
    for p,s in levels: lv[round(float(p),4)]+=float(s)
    lv[round(price,4)]+=q; cum=0;ref=None;tot=0;mine=0
    for p in sorted(lv,reverse=True):
        cum+=lv[p]
        if ref is None and cum>=target/5: ref=p
        n=0 if ref is None else max(0,round((ref-p)*100))
        sc=lv[p]*disc**n; tot+=sc
        if p==round(price,4): mine=q*disc**n
        if cum>=target: return mine/tot
    return 0.0
def best(l): return max((float(p) for p,_ in l),default=None)

# ---- longshots (V2-V4): settled non-sports markets whose ticker carries a full date (known at listing,
# so the decision time never depends on when the market actually closed) ------------------------------
import re, random
MON={m:i+1 for i,m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
def tdate(ev):
    m=re.search(r"-(\d\d)([A-Z]{3})(\d\d)(?!\d)",ev)
    if not m or m[2] not in MON: return None
    try: return dt.datetime(2000+int(m[1]),MON[m[2]],int(m[3]),17,tzinfo=dt.timezone.utc)
    except ValueError: return None
def pull_markets(part="a",cats=(),cap=210,mp=3):
    ser=[s for s in get("/series",include_volume="true")["series"] if s["category"] not in("Sports","Exotics","Culture") and s.get("frequency") not in("fifteen_min","hourly","one_off")]
    by=defaultdict(list)
    for s in ser: by[s["category"]].append(s)
    pick=[]
    for c,l in by.items():
        l.sort(key=lambda s:-float(s.get("volume_fp") or 0)); pick+=l[:35]
    if cats: pick=[s for s in pick if s["category"] in cats]; pick.sort(key=lambda s:-float(s.get("volume_fp") or 0))   # parts c-e: categories a and b never reached
    if part=="b": pick=pick[::-1]   # the time cap stops part a early; part b covers the other categories
    print("series",len(pick)); out=[]; t0=time.time()
    for i,s in enumerate(pick):
        for path,extra in(("/historical/markets",{}),("/markets",{"status":"settled"})):
            for m in pages(path,"markets",maxpages=mp,series_ticker=s["ticker"],limit=1000,**extra):
                d=tdate(m["event_ticker"])
                if d is None or d.year<2026 or m.get("result") not in("yes","no"): continue
                if ts(m["open_time"])>d.timestamp()-86400: continue
                out.append(dict(t=m["ticker"],e=m["event_ticker"],s=s["ticker"],cat=s["category"],mult=s["fee_multiplier"],mk=s["fee_type"]=="quadratic_with_maker_fees",open=ts(m["open_time"]),close=ts(m["close_time"]),settle=ts(m.get("settlement_ts") or m["close_time"]),d=d.timestamp(),res=m["result"]))
        if i%40==0: print(i,len(out),round(time.time()-t0),flush=True)
        if time.time()-t0>cap: print("time cap at series",i); break
    save("markets_"+part,out); print(len(out),Counter(m["cat"] for m in out))
if __name__=="__main__" and sys.argv[1]=="markets": GAP=.2; pull_markets(sys.argv[2],tuple(sys.argv[3].split("+")) if len(sys.argv)>3 else (),75 if len(sys.argv)>3 else 210,1 if len(sys.argv)>3 else 3)

# ---- V1: what being filled costs, from the last 14 days of real trades in the same markets -----------
def lip_rows(tag="1",qs=(100,300,1000)):
    b=load("books"+tag); mk=load("books1")["markets"]; now=b["t"]; prog=defaultdict(float)
    for p in load("programs"):
        if p["incentive_type"]=="liquidity" and ts(p["start_date"])<=now<ts(p["end_date"]):
            prog[p["market_ticker"]]+=p["period_reward"]/1e4/((ts(p["end_date"])-ts(p["start_date"]))/86400)
    out={}
    for t,bk in b["books"].items():
        m=mk.get(t); y=bk.get("yes_dollars") or []; n=bk.get("no_dollars") or []; yb,nb=best(y),best(n)
        if not m or t not in prog or yb is None or nb is None or yb+nb>=1: continue
        if not .10<=(yb+1-nb)/2<=.90 or ts(m["close_time"])<now+14*86400: continue
        r=dict(t=t,e=m["event_ticker"],yb=yb,nb=nb,day=prog[t],v24=float(m["volume_24h_fp"] or 0))
        for q in qs:
            sy,sn=share(y,yb,q),share(n,nb,q); r["share%d"%q]=(sy+sn)/2 if sy and sn else 0.; r["cap%d"%q]=q*(yb+nb)
        out[t]=r
    return out
def pull_tapes(ntop=450):
    R=lip_rows(); T=sorted(R,key=lambda t:-R[t]["share300"]*R[t]["day"]/R[t]["cap300"])[:ntop]
    end=int(load("books1")["t"]); st=end-15*86400; cand={}; tr={}
    for i in range(0,len(T),25):
        for m in get("/markets/candlesticks",market_tickers=",".join(T[i:i+25]),start_ts=st,end_ts=end,period_interval=60,include_latest_before_start="true").get("markets",[]):
            cand[m["market_ticker"]]=[(c["end_period_ts"],fl((c.get("yes_bid")or{}).get("close_dollars")),fl((c.get("yes_ask")or{}).get("close_dollars")),fl(c.get("volume_fp")) or 0) for c in m["candlesticks"]]
    for t in T:
        if sum(c[3] for c in cand.get(t,[]))==0: tr[t]=[]; continue
        tr[t]=[(ts(x["created_time"]),fl(x["yes_price_dollars"]),fl(x["count_fp"]),x.get("taker_side") or x.get("taker_outcome_side")) for x in pages("/markets/trades","trades",maxpages=5,ticker=t,min_ts=st,limit=1000)]
    save("tapes",dict(end=end,cand=cand,tr=tr)); print(len(cand),sum(map(len,tr.values())))
if __name__=="__main__" and sys.argv[1]=="tapes": GAP=.2; pull_tapes()

# ---- V5: event sums. Safe trade: NO on every leg of a mutually exclusive event ---------------------
def tfee(p,q,mult): 
    import math; return math.ceil(.07*mult*q*p*(1-p)*100-1e-9)/100
def pull_sums():
    ev=[];c=None
    for _ in range(80):
        r=get("/events",status="open",with_nested_markets="true",limit=200,**({"cursor":c} if c else {}))
        for e in r.get("events",[]):
            if e.get("mutually_exclusive") and len(e.get("markets") or [])>=2:
                ms=[m for m in e["markets"] if m.get("status")=="active"]
                ev.append(dict(e=e["event_ticker"],s=e["series_ticker"],cat=e.get("category"),n=len(ms),close=max([ts(m["close_time"]) for m in ms] or [0]),
                    legs=[(m["ticker"],fl(m["yes_bid_dollars"]) or 0,fl(m.get("yes_bid_size_fp")) or 0,fl(m["yes_ask_dollars"]) or 1) for m in ms]))
        c=r.get("cursor")
        if not c: break
    save("sums1",dict(t=time.time(),ev=ev)); return ev
def score_sums(ev,mult=1.):
    hits=[]
    for e in ev:
        L=[l for l in e["legs"] if l[1]>0 and l[2]>0]; S=sum(l[1] for l in L)
        if S<=1 or len(L)<2: continue
        q=min(l[2] for l in L)//1
        if q<1: hits.append(dict(e=e["e"],S=S,q=0,net=0,cap=0,close=e["close"],T=[l[0] for l in L],gross1=S-1)); continue
        net=q*(S-1)-sum(tfee(l[1],q,mult) for l in L)
        hits.append(dict(e=e["e"],S=round(S,3),q=q,net=net,cap=q*sum(1-l[1] for l in L),close=e["close"],T=[l[0] for l in L]))
    return hits
if __name__=="__main__" and sys.argv[1]=="sums":
    GAP=.2; ev=pull_sums(); h=score_sums(ev); g=[x for x in h if x["net"]>0]
    print("ME events",len(ev),"sum bids>1:",len(h),"net>0 after fee:",len(g),"total net $",round(sum(x["net"] for x in g),2))
    # second look at the same events, to see whether the quote is still there
    save("sums_hits",g); time.sleep(60)
    T=[t for x in g for t in x["T"]]; q={}
    for i in range(0,len(T),100):
        for b in get("/markets/orderbooks",tickers=T[i:i+100]).get("orderbooks",[]):
            y=b["orderbook_fp"].get("yes_dollars") or []; p=best(y) or 0; q[b["ticker"]]=(p,sum(float(s) for a,s in y if float(a)==p))
    n2=[]
    for x in sorted(g,key=lambda x:-x["net"]):
        e2=score_sums([dict(e=x["e"],close=x["close"],legs=[(t,*q.get(t,(0,0)),1) for t in x["T"]])]); v=e2[0]["net"] if e2 else 0
        n2.append(v); 
        if len(n2)<=25: print(x["e"],"legs",len(x["T"]),"S",x["S"],"q",x["q"],"net",round(x["net"],2),"cap",round(x["cap"]),"days",round((x["close"]-time.time())/86400),"| 60s later net",round(v,2))
    print("still there after 60s:",sum(v>0 for v in n2),round(sum(max(v,0) for v in n2),2))

def lip_sim(tapes,rows,q,t0,t1,delay=60,hold=86400):
    """Worst-case fills for a quote of q contracts a side, refreshed hourly at the best bid on each side.
    Every contract a taker trades at or through our price is assumed to hit us first, up to q per side per
    hour. Each fill is marked at the mid `hold` seconds later (24 h: we do not get to exit at once).
    Returns {ticker: (mark-to-market $ per day, filled contracts per day, days quoted)}. Maker fee 0."""
    import bisect
    out={}
    for t in rows:
        c=[x for x in tapes["cand"].get(t,[]) if x[1] and x[2] and 0<x[1]<x[2]<1]
        if len(c)<30: continue
        times=[x[0] for x in c]; tr=sorted(tapes["tr"].get(t,[])); ti=[x[0] for x in tr]; pnl=fil=0.; n=0; e=min(t1,tapes["end"]-hold)
        for j,(tt,b,a,_) in enumerate(c):
            if not t0<=tt<e: continue
            n+=1; k=bisect.bisect_right(times,tt+3600+hold)-1; mid=(c[k][1]+c[k][2])/2; sy=sn=0.
            for x in tr[bisect.bisect_right(ti,tt+delay):bisect.bisect_right(ti,tt+3600)]:
                if x[3]=="no" and x[1]<=b+1e-9: sy+=x[2]
                if x[3]=="yes" and x[1]>=a-1e-9: sn+=x[2]
            sy,sn=min(sy,q),min(sn,q); pnl+=sy*(mid-b)+sn*(a-mid); fil+=sy+sn
        if n: out[t]=(pnl/(n/24),fil/(n/24),n/24)
    return out

# ---- V2-V4 pulls and scoring -----------------------------------------------------------------------
def pull_quotes(cap_per_date=100,limit_s=130):
    M={m["t"]:m for x in "abcde" if os.path.exists(os.path.join(DATA,"markets_%s.json.gz"%x)) for m in load("markets_"+x)}
    rnd=random.Random(0); g=defaultdict(list)
    for m in M.values():
        for h in(7,1):
            T=m["d"]-h*86400
            if m["open"]<=T-3600 and m["close"]>T+3600: g[(h,T)].append(m)   # still open when we act: knowable then
    out=[];keys=sorted(g); rnd.shuffle(keys); t0=time.time(); n=0
    for h,T in keys:
        if time.time()-t0>limit_s: print("time cap after",n,"of",len(keys),"date-horizons"); break
        l=g[(h,T)]; l=rnd.sample(l,cap_per_date) if len(l)>cap_per_date else l; n+=1
        R={m["market_ticker"]:m["candlesticks"] for m in get("/markets/candlesticks",market_tickers=",".join(m["t"] for m in l),start_ts=int(T-3600),end_ts=int(T+7200),period_interval=60).get("markets",[])}
        sig=[]
        for m in l:
            c={x["end_period_ts"]:x for x in R.get(m["t"],[])}; a,b=c.get(int(T)),c.get(int(T+3600))
            if not a or not b: continue
            f=lambda x,s:fl((x.get(s)or{}).get("close_dollars"))
            r=dict(m,h=h,T=T,b0=f(a,"yes_bid"),a0=f(a,"yes_ask"),b1=f(b,"yes_bid"),a1=f(b,"yes_ask")); out.append(r)
            if h==7 and r["b0"] and .02<=r["b0"]<=.10 and r["a0"]: sig.append(r)
        for i in range(0,len(sig),50):
            q={m["market_ticker"]:m["candlesticks"] for m in get("/markets/candlesticks",market_tickers=",".join(m["t"] for m in sig[i:i+50]),start_ts=int(T+3600),end_ts=int(min(T+9*86400,time.time())),period_interval=60).get("markets",[])}
            for r in sig[i:i+50]:
                C=[x for x in q.get(r["t"],[]) if x["end_period_ts"]>T+3600]
                r["maxp"]=max([fl((x.get("price")or{}).get("high_dollars")) or 0 for x in C] or [0]); r["volafter"]=sum(fl(x.get("volume_fp")) or 0 for x in C)
    save("quotes",out); print("quotes",len(out))
def ci(rows,rounds=2000):
    """pooled return per dollar tied up and per-contract cents, 95% range resampling events"""
    import numpy as np
    if not rows: return None
    g=defaultdict(lambda:[0.,0.,0]); 
    for r in rows: x=g[r["e"]]; x[0]+=r["pnl"]; x[1]+=r["cost"]; x[2]+=1
    a=np.array(list(g.values())); rng=np.random.default_rng(0); ix=rng.integers(0,len(a),(rounds,len(a))); s=a[ix].sum(1)
    return dict(n=len(rows),events=len(a),cents=round(100*a[:,0].sum()/len(rows),2),ret=round(100*a[:,0].sum()/a[:,1].sum(),2),lo=round(100*float(np.percentile(s[:,0]/s[:,1],2.5)),2),hi=round(100*float(np.percentile(s[:,0]/s[:,1],97.5)),2),yes_rate=round(sum(r["res"]=="yes" for r in rows)/len(rows),4),price=round(sum(r["px"] for r in rows)/len(rows),4),days=round(sum(r["settle"]-r["T"] for r in rows)/len(rows)/86400,1),worst=round(min(r["pnl"] for r in rows),2))
def longshots():
    import math
    Q=load("quotes"); d=sorted(r["T"] for r in Q); cut=min(d)+.6*(max(d)-min(d)); res={}
    F=lambda p,m:math.ceil(7*m*p*(1-p)*100-1e-9)/100/100        # 100-lot order, rounded up, per contract
    for v,h in(("V2",7),("V3",1),("V4",7),("V4touch",7)):
        rows=[]
        for r in Q:
            if r["h"]!=h or not r["b0"] or not .02<=r["b0"]<=.10: continue
            if v in("V2","V3"):
                if not r["b1"]: continue
                px=r["b1"]; fee=F(px,r["mult"])                 # next hour's bid, not the one that gave the signal
            else:
                if not r["a0"] or "maxp" not in r: continue
                px=r["a0"]; fee=.25*F(px,r["mult"]) if r["mk"] else 0.
                if not(r["maxp"]>px+1e-9 if v=="V4" else r["maxp"]>=px-1e-9): continue
            pnl=px-fee-(r["res"]=="yes"); rows.append(dict(r,px=px,pnl=pnl,cost=1-px+fee))
        for n,s in(("dev",[r for r in rows if r["T"]<=cut]),("held",[r for r in rows if r["T"]>cut])):
            res[v,n]=ci(s); print(v,n,res[v,n])
        for c in sorted({r["cat"] for r in rows}): print("   ",v,c,{n:(lambda x:x and (x["n"],x["events"],x["ret"],x["lo"],x["hi"]))(ci([r for r in rows if r["cat"]==c and (r["T"]<=cut)==(n=="dev")],300)) for n in("dev","held")})
    print("cut",dt.datetime.fromtimestamp(cut,dt.timezone.utc),"from",dt.datetime.fromtimestamp(min(d),dt.timezone.utc),"to",dt.datetime.fromtimestamp(max(d),dt.timezone.utc),"quotes",len(Q))
if __name__=="__main__" and sys.argv[1]=="quotes": GAP=.15; pull_quotes()
if __name__=="__main__" and sys.argv[1]=="longshots": longshots()

def lip_eval():
    import statistics as st
    tp=load("tapes"); R=lip_rows(); end=tp["end"]; t0=end-15*86400; cut=t0+.6*15*86400
    later={x:lip_rows(x) for x in "23456" if os.path.exists(os.path.join(DATA,"books%s.json.gz"%x))}
    U=[t for t in tp["cand"] if t in R]
    print("eligible markets",len(R),"| with tape",len(U),"| pool $/day, all eligible",round(sum(r["day"] for r in R.values())))
    for q,ns in((100,(5,)),(300,(5,16)),(1000,(5,))):
        dev,held=lip_sim(tp,U,q,t0,cut),lip_sim(tp,U,q,cut,end)
        ok=[t for t in U if t in dev and t in held and dev[t][2]>=4 and R[t]["share%d"%q]>0]
        k="share%d"%q
        a=[R[t][k]*R[t]["day"] for t in ok]; print(f"\nq={q}: {len(ok)} markets; mean per market per day: reward {st.mean(a):.2f}, fill P&L dev {st.mean(dev[t][0] for t in ok):.2f} held {st.mean(held[t][0] for t in ok):.2f}, filled/day held {st.mean(held[t][1] for t in ok):.0f}")
        for n in ns:
            pick=[];seen=set()
            for t in sorted(ok,key=lambda t:-(R[t][k]*R[t]["day"]+dev[t][0])/R[t]["cap%d"%q]):
                if R[t]["e"] in seen: continue
                seen.add(R[t]["e"]); pick.append(t)
                if len(pick)==n: break
            cap=sum(R[t]["cap%d"%q] for t in pick); rew=sum(R[t][k]*R[t]["day"] for t in pick); hd=[held[t][0] for t in pick]
            print(f"  {n} markets, capital ${cap:.0f}: reward/day today ${rew:.2f}; fill P&L/day dev ${sum(dev[t][0] for t in pick):.2f}, held ${sum(hd):.2f} (worst market ${min(hd):.2f}); net held ${rew+sum(hd):.2f}/day; if rivals cut our share to 1/4: ${rew/4+sum(hd):.2f}/day; break-even share of today's reward {max(0,-sum(hd))/rew:.0%}")
            for x,L in later.items():
                print("     reward/day at snapshot",x,"(%d min later)"%((load("books"+x)["t"]-end)/60),round(sum(L[t][k]*L[t]["day"] for t in pick if t in L),2),"markets still eligible",sum(t in L for t in pick))
            for t in pick[:6]: print("      ",t,f"pool {R[t]['day']:.0f} share {R[t][k]:.2f} yes bid {R[t]['yb']:.2f} no bid {R[t]['nb']:.2f} fills/day {held[t][1]:.0f} dev {dev[t][0]:.2f} held {held[t][0]:.2f}")
if __name__=="__main__" and sys.argv[1]=="lip": lip_eval()

def lip_inv(tp,rows,R,q,t0,t1):
    """Same V1 quotes and the same worst-case fills, but with a real inventory limit (net position at most q a
    side; a side that is full stops quoting and stops earning) and an exit at the bid plus taker fee at the end.
    Capital = q*(yb+nb) of resting orders + up to q contracts held. Reward share and pool are today's, assumed constant."""
    import bisect
    out={}
    for t in rows:
        c=[x for x in tp["cand"].get(t,[]) if x[1] and x[2] and 0<x[1]<x[2]<1 and t0<=x[0]<t1]
        if len(c)<48: continue
        tr=sorted(tp["tr"].get(t,[])); ti=[x[0] for x in tr]; pos=0.;cash=0.;on=0;fills=0.;worst=0.
        for tt,b,a,_ in c:
            cy,cn=max(0,min(q,q-pos)),max(0,min(q,q+pos)); on+=(cy>=1)+(cn>=1)
            for x in tr[bisect.bisect_right(ti,tt+60):bisect.bisect_right(ti,tt+3600)]:
                if x[3]=="no" and x[1]<=b+1e-9 and cy>0: f=min(cy,x[2]); cy-=f; pos+=f; cash-=f*b; fills+=f
                if x[3]=="yes" and x[1]>=a-1e-9 and cn>0: f=min(cn,x[2]); cn-=f; pos-=f; cash+=f*a; fills+=f
            worst=min(worst,cash+pos*(b if pos>0 else a))
        px=b if pos>0 else a; pnl=cash+pos*px-.07*abs(pos)*px*(1-px); days=len(c)/24
        out[t]=(pnl/days, R[t]["share%d"%q]*R[t]["day"]*on/(2*len(c)), fills/days, on/(2*len(c)), worst, q*(R[t]["yb"]+R[t]["nb"])+q*max(R[t]["yb"],R[t]["nb"]))
    return out
def lip_inv_eval():
    import numpy as np
    tp=load("tapes"); R=lip_rows(); end=tp["end"]; t0=end-15*86400; cut=t0+9*86400; U=[t for t in tp["cand"] if t in R]
    for q,n in((100,3),(300,8),(100,25)):
        dev,held=lip_inv(tp,U,R,q,t0,cut),lip_inv(tp,U,R,q,cut,end); ok=[t for t in U if t in dev and t in held and R[t]["share%d"%q]>0]
        m=lambda D,i:np.mean([D[t][i] for t in ok]); print(f"\nq={q}: {len(ok)} markets, mean per market-day: fill P&L dev {m(dev,0):.2f} held {m(held,0):.2f} | reward dev {m(dev,1):.2f} held {m(held,1):.2f} | on-quote {m(held,3):.0%}")
        pick=[];seen=set()
        for t in sorted(ok,key=lambda t:-(dev[t][0]+dev[t][1])/dev[t][5]):
            if R[t]["e"] not in seen: seen.add(R[t]["e"]); pick.append(t)
            if len(pick)==n: break
        P=np.array([held[t][0] for t in pick]); W=np.array([held[t][1] for t in pick]); cap=sum(held[t][5] for t in pick)
        rng=np.random.default_rng(0); ix=rng.integers(0,n,(4000,n)); B=(P+W)[ix].sum(1); B4=(P+W/4)[ix].sum(1)
        print(f"  pick {n} on dev: capital ${cap:.0f}; dev P&L {sum(dev[t][0] for t in pick):.2f} reward {sum(dev[t][1] for t in pick):.2f} /day; HELD fill P&L ${P.sum():.2f}, reward ${W.sum():.2f}, net ${P.sum()+W.sum():.2f}/day [{np.percentile(B,2.5):.2f}, {np.percentile(B,97.5):.2f}]; quarter share ${P.sum()+W.sum()/4:.2f}/day [{np.percentile(B4,2.5):.2f}, {np.percentile(B4,97.5):.2f}]; losing markets {(P+W<0).sum()}; worst mark ${min(held[t][4] for t in pick):.0f}; break-even share {max(0,-P.sum())/W.sum():.0%}")
        for t in pick[:8]: print("     ",t,f"pool {R[t]['day']:.0f} share {R[t]['share%d'%q]:.2f} spread {1-R[t]['yb']-R[t]['nb']:.2f} fills/day {held[t][2]:.0f} P&L {held[t][0]:.2f} reward {held[t][1]:.2f}")
if __name__=="__main__" and sys.argv[1]=="lip2": lip_inv_eval()
