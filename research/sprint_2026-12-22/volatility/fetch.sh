#!/bin/sh
# Public data only, no keys. Run from this folder.
mkdir -p data; cd data
for i in VIX VIX3M PUT BXM; do curl -sL -o $i.csv https://cdn.cboe.com/api/global/us_indices/daily_prices/${i}_History.csv; done
for s in SPY SVXY PBP WTPI XYLD SVIX %5EPUT %5EVIX3M; do
  curl -s -A "Mozilla/5.0" -o "y_${s#%5E}.json" "https://query1.finance.yahoo.com/v8/finance/chart/$s?period1=0&period2=1798000000&interval=1d&events=div%2Csplit&includeAdjustedClose=true"; done
curl -s -o TB3.csv "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
