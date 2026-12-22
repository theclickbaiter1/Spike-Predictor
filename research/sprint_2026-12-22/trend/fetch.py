"""Download daily Yahoo history (raw close, adjusted close, dividends) into data/."""
import json, pathlib, time, requests, pandas as pd
D=pathlib.Path(__file__).parent/"data"; D.mkdir(exist_ok=True)
T=["SPY","EFA","IEF","GLD","DBC","AGG","BIL","GC=F","PCRIX","VBMFX","VFINX","VGTSX","^IRX","^GSPC"]
for t in T:
    r=requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{t}",
        params=dict(period1=0,period2=int(time.time()),interval="1d",events="div,splits"),
        headers={"User-Agent":"Mozilla/5.0"},timeout=40); r.raise_for_status()
    x=r.json()["chart"]["result"][0]; q=x["indicators"]["quote"][0]
    idx=pd.to_datetime(x["timestamp"],unit="s",utc=True).tz_convert("America/New_York").normalize().tz_localize(None)
    d=pd.DataFrame({"open":q["open"],"close":q["close"],"adj":x["indicators"].get("adjclose",[{"adjclose":q["close"]}])[0]["adjclose"]},index=idx)
    ev=x.get("events",{}); dv=pd.Series(0.0,index=idx)
    for e in ev.get("dividends",{}).values():
        k=pd.Timestamp(e["date"],unit="s",tz="UTC").tz_convert("America/New_York").normalize().tz_localize(None)
        if k in dv.index: dv[k]+=e["amount"]
    d["div"]=dv; d=d[~d.index.duplicated(keep="last")].dropna(subset=["close"])
    d.to_csv(D/(t.replace("^","_").replace("=","_")+".csv"))
    print(t,d.index[0].date(),d.index[-1].date(),len(d),"divs",int((d["div"]>0).sum()),"splits",len(ev.get("splits",{})),round(d.close.iloc[-1],2))
