"""Ten-seed chronological Morris evaluation. Checkpoints every completed fit.
Run from any directory using the project virtual environment.
"""
from pathlib import Path
from datetime import datetime, timezone
import json, time
import numpy as np
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier
from morris_features_for_team import load_features
from morris_proposal_comparison import metrics, best_threshold

OUT = Path(__file__).resolve().parent
DEST = OUT/'morris_team_10seed_results.json'
SEEDS = list(range(2026, 2036))

def main():
    start = time.time()
    _, y, features = load_features()
    n = len(y); a = int(.70*n); b = int(.85*n)
    old = json.loads((OUT/'morris_model_extensions_results.json').read_text(encoding='utf8'))
    cfg = {r['name']:r['params'] for r in old['results']}
    obj = json.loads(DEST.read_text(encoding='utf8')) if DEST.exists() else {
        'status':'running', 'dataset':'Morris New Gas Pipeline', 'split':'chronological 70/15/15',
        'features':'raw + delta1 + causal rolling mean/std/range 5,20; current row included',
        'imputation':'median fitted on training', 'threshold':'validation macro F1',
        'train_rows':a,'validation_rows':b-a,'test_rows':n-b,'seeds':SEEDS,'runs':[]}
    for name, X in features.items():
        imp = SimpleImputer(strategy='median').fit(X.iloc[:a])
        xx = imp.transform(X).astype(np.float32)
        for seed in SEEDS:
            if any(r['group']==name and r['seed']==seed for r in obj['runs']):
                continue
            params = dict(cfg[name]); params['random_state'] = seed
            model = XGBClassifier(**params)
            model.fit(xx[:a], y[:a], verbose=False)
            pv = model.predict_proba(xx[a:b])[:,1]
            th = best_threshold(y[a:b], pv)
            pt = model.predict_proba(xx[b:])[:,1]
            row = {'group':name,'seed':seed,'params':params,'threshold':float(th),
                   'validation':metrics(y[a:b], (pv>=th).astype(int), pv),
                   'test':metrics(y[b:], (pt>=th).astype(int), pt)}
            obj['runs'].append(row)
            DEST.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
            print(name,seed,round(row['test']['macro_f1'],4),flush=True)
    summary = {}
    for name in features:
        v = [r['test']['macro_f1'] for r in obj['runs'] if r['group']==name]
        summary[name] = {'mean':float(np.mean(v)), 'sd':float(np.std(v,ddof=1)), 'n':len(v)}
    obj.update(status='complete', summary=summary, completed_utc=datetime.now(timezone.utc).isoformat(),
               elapsed_this_run_seconds=round(time.time()-start,1),
               limitations=['All seeds use the same chronological split.', 'Not an independent plant evaluation.'])
    DEST.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__ == '__main__':
    main()
