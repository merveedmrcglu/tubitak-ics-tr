from base import *
from morris_features_for_team import load_features
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
import gc
root=D/'Ek_Dogrulama';root.mkdir(exist_ok=True)
df,_,g=load_features()
a=int(len(df)*.7);b=int(len(df)*.85)
X=g['Füzyon'].to_numpy(dtype='float32')
assert not any('result' in s.lower() or 'time'==s.lower() for s in g['Füzyon'].columns)
y=df['categorized result'].iloc[:a].astype(int).to_numpy()
del df,g;gc.collect()
imp=SimpleImputer(strategy='median',add_indicator=True)
tr=imp.fit_transform(X[:a]);rest=imp.transform(X[a:]);del X;gc.collect()
for seed in range(2026,2036):
 path=root/f'aux_{seed}.npz'
 if path.exists():continue
 cool()
 model=ExtraTreesClassifier(n_estimators=64,random_state=seed,n_jobs=1,min_samples_leaf=2,max_features='sqrt').fit(tr,y)
 assert list(model.classes_)==list(range(8))
 probs=model.predict_proba(rest)
 np.savez_compressed(path,val=probs[:b-a],test=probs[b-a:])
 print(seed,flush=True)
 del model;gc.collect()
