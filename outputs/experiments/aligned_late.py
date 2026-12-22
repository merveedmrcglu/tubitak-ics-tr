from base import *
from morris_features_for_team import load_features
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
df,y,g=load_features();x=list(g.values())[0];a=int(len(y)*.7);b=int(len(y)*.85)
xx=SimpleImputer(strategy='median').fit(x.iloc[:a]).transform(x).astype('f')
cfg=json.loads((P/'morris_team_10seed_results.json').read_text(encoding='utf8'))
for seed in range(2026,2036):
 dest=D/f'aligned_late_{seed}.json'
 if dest.exists():continue
 params=next(r['params'] for r in cfg['runs'] if r['group']=='Ağ' and r['seed']==seed)
 model=XGBClassifier(**dict(params,n_jobs=2)).fit(xx[:a],y[:a])
 z=np.load(D/f'lstm_{seed}.npz')
 V=np.c_[model.predict_proba(xx[a:b])[:,1],z['v']];T=np.c_[model.predict_proba(xx[b:])[:,1],z['t']]
 cut=len(V)//2
 sc=StandardScaler().fit(V[:cut])
 lr=LogisticRegression(random_state=seed).fit(sc.transform(V[:cut]),y[a:a+cut])
 val=lr.predict_proba(sc.transform(V[cut:]))[:,1]
 labels=y[a+cut:b]
 grid=np.unique(np.r_[0.,np.quantile(val,np.linspace(.001,.999,1000)),1.])
 order=np.argsort(val);k=np.searchsorted(val[order],grid)
 fn=np.r_[0,np.cumsum(labels[order])][k]
 tn=k-fn;tp=int(labels.sum())-fn;fp=len(labels)-k-tp
 scores=tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn)
 t=float(grid[np.argmax(scores)])
 pr=lr.predict_proba(sc.transform(T))[:,1]
 save(dest,dict(**calc(y[b:],pr>=t),th=t,weights=lr.coef_.tolist(),protocol='network and process LSTM, logistic fit on first half of validation, max validation macro-F1 on second half'))
