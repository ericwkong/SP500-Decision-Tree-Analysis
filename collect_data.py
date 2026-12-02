"""Optional network collection route; not run in the offline analysis environment."""
from pathlib import Path
from io import StringIO
import pandas as pd
import requests
ROOT=Path(__file__).resolve().parent
SP='https://sp500.net/sp500_monthly_data?from=1927-12&to=2026-11'
VIX='https://raw.githubusercontent.com/datasets/finance-vix/main/data/vix-monthly.csv'
response=requests.get(SP,timeout=40); response.raise_for_status()
tables=pd.read_html(StringIO(response.text))
market=next(t for t in tables if {'Month','Close'}.issubset(t.columns)).copy()
market['month']=pd.PeriodIndex(market['Month'].astype(str),freq='M')
market['sp500_close']=pd.to_numeric(market['Close'].astype(str).str.replace(',','',regex=False))
response=requests.get(VIX,timeout=40); response.raise_for_status()
v=pd.read_csv(StringIO(response.text)); v['month']=pd.to_datetime(v.Date).dt.to_period('M'); v=v.rename(columns={'Close':'vix_close'})
combined=market[['month','sp500_close']].merge(v[['month','vix_close']],on='month',validate='one_to_one').set_index('month').sort_index().loc['2010-01':'2025-12']
assert combined.index.equals(pd.period_range('2010-01','2025-12',freq='M')) and combined.notna().all().all()
lines=['# year: 12 S&P 500 month-end closes; 12 VIX month-end closes']
for year in range(2010,2026):
    d=combined.loc[str(year)]
    lines.append(f'{year}: '+ ' '.join(f'{x:.2f}' for x in d.sp500_close)+'; '+' '.join(f'{x:.2f}' for x in d.vix_close))
(ROOT/'data').mkdir(exist_ok=True)
(ROOT/'data'/'source_monthly.txt').write_text('\n'.join(lines)+'\n')
print('Saved',len(combined),'monthly observations. Run analysis.py next.')
