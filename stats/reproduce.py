# coding: utf-8
"""Recompute paired tests, ordinary sample SD, bootstrap intervals and ordinal agreement from reported aggregate inputs."""
from pathlib import Path
import csv,itertools,statistics,collections,json
import numpy as np
from scipy.stats import wilcoxon
D=Path(__file__).resolve().parent
def table(f):
 with (D/f).open(encoding='utf-8-sig') as src:return list(csv.DictReader(src,delimiter=';'))
def stat(x):
 x=np.asarray(x,float)
 lo,hi=np.percentile(np.random.default_rng(2209).choice(x,(20000,len(x))).mean(axis=1),[2.5,97.5])
 return [round(float(v),7) for v in (np.mean(x),np.std(x,ddof=1),lo,hi)]
def exact(d):
 a=[abs(i) for i in d if i];s=0;counts={0:1}
 for x in d:
  if x==0:continue
  r=2*sum(i<abs(x) for i in a)+a.count(abs(x))+1
  s+=r if x>0 else -r
  t=collections.Counter()
  for k,m in counts.items():t[k+r]+=m;t[k-r]+=m
  counts=t
 return sum(v for k,v in counts.items() if abs(k)>=abs(s))/2**len(a)
def alpha(rows):
 values=list(itertools.chain.from_iterable(rows))
 freq=collections.Counter(values)
 rank={k:sum(freq[i] for i in freq if i<k)+freq[k]/2 for k in freq}
 def d(x,y):return (rank[x]-rank[y])**2
 expected=statistics.mean(d(i,j) for i,j in itertools.combinations(values,2))
 observed=statistics.mean(d(i,j) for r in rows for i,j in itertools.combinations(r,2))
 return 1-observed/expected if expected else None
def evaluate():
 res={}
 for file in ['morris.csv','hai.csv']:
  rows=table(file);assert len(rows)==len({r['seed'] for r in rows})==10
  res[file]={k:stat([float(r[k]) for r in rows]) for k in rows[0] if k!='seed'}
  if file=='morris.csv':
   e=[float(r['early']) for r in rows];best=[max(float(r['network']),float(r['process_xgb'])) for r in rows]
   res['gain']=stat(np.subtract(e,best));res['H1_p']=float(wilcoxon(e,best,method='exact').pvalue)
 gr=table('h2.csv');assert len(gr)==30
 d=[int(r['with_sum9'])-int(r['without_sum9']) for r in gr]
 res['H2_p']=exact(d);res['H2_gain']=stat(np.array(d)/9)
 for k in ['with_sum9','without_sum9']:res[k]=stat([int(r[k])/9 for r in gr])
 a=table('agreement.csv')
 for trial in ['quality','rag']:
  sub=[r for r in a if r['trial']==trial];ids=sorted({r['item'] for r in sub})
  assert len(ids)==(30 if trial=='quality' else 60)
  assert all(sum(r['item']==i for r in sub)==3 for i in ids)
  res[trial+'_alpha']={k:alpha([[int(r[k]) for r in sub if r['item']==i] for i in ids]) for k in ['clarity','technical','action','fidelity']}
  res[trial+'_primary']=stat([statistics.mean(int(r[k]) for r in sub if r['item']==i for k in ['clarity','technical','action']) for i in ids])
 return res
if __name__=='__main__':
 r=evaluate()
 assert round(r['H1_p'],6)==.001953 and round(r['H2_p'],5)==.14710
 (D/'results.json').write_text(json.dumps(r,indent=2),'utf8')
 print('OK')
