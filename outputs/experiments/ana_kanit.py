import json,numpy as np,pandas as pd
from pathlib import Path
D=Path(__file__).resolve().parent
df=pd.read_csv(D.parents[1]/'work/morris/IanArffDataset.arff',skiprows=31,header=None,na_values='?').sort_values(16,kind='mergesort')
a=int(.7*len(df));ok=df[17].to_numpy()[:a]==0
ts=df[16].to_numpy();fun=df[1].to_numpy()
rows=[]
with (D.parent/'TUBITAK_2209A_Tam_Proje'/'morris_all_test_alerts_evidence.jsonl').open(encoding='utf8') as src:
 for l in src:
  r=json.loads(l);r['top5']=r.pop('top_contributions')
  rows.append(r)
ids=np.array([r['row_index'] for r in rows])
assert len(set(ids))==9006 and min(ids)>=int(.85*len(df))
assert all(abs(float(r['time'])-ts[i])<1e-5 and r['attack_probability']>=r['decision_threshold'] for r,i in zip(rows,ids))

for i,r in zip(ids,rows):
 r.update(start_time=float(ts[i-19]),end_time=float(ts[i]),function_code=int(fun[i]),expected_definition='training normal median',schema='Morris_temporal_1.1')
cols=['address','function','length','setpoint','gain','reset rate','deadband','cycle time','rate','system mode','control scheme','pump','solenoid','pressure measurement','crc rate','command response']
for j,c in enumerate(cols):
 s=df[j];data={c:s,c+'__delta1':s.diff().fillna(0)}
 for w in [5,20]:
  g=s.rolling(w,min_periods=1);data[c+f'__mean{w}']=g.mean();data[c+f'__std{w}']=g.std().fillna(0);data[c+f'__range{w}']=g.max()-g.min()
 for name,series in data.items():
  vals=series.to_numpy();expected=float(np.nanmedian(vals[:a][ok]));median=float(np.nanmedian(vals[:a]))
  for r,v in zip(rows,vals[ids]):
   for item in r['top5']:
    if item['feature']!=name:continue
    item.update(expected=expected,observed=None if not np.isfinite(v) else float(v),imputed=bool(not np.isfinite(v)))
    assert (item['value'] is None)==item['imputed']
    if not item['imputed']:assert np.isclose(item['value'],v,rtol=1e-5),(name,v,item)
    item['model_input']=median if item['imputed'] else float(v)
assert len(rows)==9006 and all(len(r['top5'])==5 for r in rows) and all('expected' in i for r in rows for i in r['top5'])
with (D/'Ana_Alarm_Kanitlari.tmp').open('w',encoding='utf8') as dst:
 for r in rows:dst.write(json.dumps(r,allow_nan=False)+'\n')
print(len(rows))

(D/'Ana_Alarm_Kanitlari.tmp').replace(D/'Ana_Alarm_Kanitlari.jsonl')
