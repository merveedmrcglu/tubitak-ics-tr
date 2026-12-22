"""Event-level metrics for the frozen scaled top-3 LSTM scoring protocol."""
from pathlib import Path
import copy,json,sys,time
import numpy as np
import pandas as pd
from base import cool,P,D
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from hai_lstm_ae_full_strict_10seed import LSTMAE, windows, get_features, metric, DATA, WINDOW
from hai_lstm_residual_scoring import residuals
from hai_iforest_event_metrics_10seed import event_stats
ROOT=P
sys.path.insert(0,str(ROOT/'vendor'/'etapr_pkg'))
from eTaPR_pkg import etapr,tapr
DEST=D/'TaPR_10.json'

def main():
    t0=time.time();torch.set_num_threads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    frames=[pd.read_csv(DATA/f'train{i}.csv.gz') for i in range(1,4)]
    cols=get_features(frames[0]);cut=int(len(frames[2])*.85)
    tr=np.concatenate([frames[0][cols].to_numpy(np.float32),frames[1][cols].to_numpy(np.float32),
                       frames[2].iloc[:cut][cols].to_numpy(np.float32)])
    va=frames[2].iloc[cut:][cols].to_numpy(np.float32)
    keep=np.isfinite(tr).any(0)&(np.nanmax(tr,0)!=np.nanmin(tr,0));cols=[c for c,k in zip(cols,keep) if k]
    imp=SimpleImputer(strategy='median');a=imp.fit_transform(tr[:,keep]);sc=MinMaxScaler().fit(a)
    transform=lambda x:np.clip(sc.transform(imp.transform(x)),0,1).astype('float32')
    xtr=np.clip(sc.transform(a),0,1).astype('float32');xv=transform(va[:,keep]);del frames,tr,a
    tw=windows(xtr,10);vw=windows(xv,1)
    tests=[]
    for i in range(1,6):
        d=pd.read_csv(DATA/f'test{i}.csv.gz')
        tests.append((transform(d[cols].to_numpy(np.float32)),d.attack.to_numpy(np.uint8)))
    obj=json.loads(DEST.read_text(encoding='utf8')) if DEST.exists() else {
        'status':'running','protocol':'Frozen LSTM scaled top-3, q99.9 normal validation; full event intervals; first 59 rows unscored (no alarms).',
        'etapr_parameters':{'theta_p':.5,'theta_r':.1,'delta':0.},'seeds':list(range(2026,2036)),'runs':[]}
    for seed in obj['seeds']:
        if any(r['seed']==seed for r in obj['runs']):continue
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        model=LSTMAE(len(cols)).to(device);opt=torch.optim.Adam(model.parameters(),lr=.001)
        best=float('inf');state=None;wait=0
        for epoch in range(1,11):
            cool();model.train();ids=rng.permutation(len(tw))
            for j in range(0,len(ids),256):
                x=torch.from_numpy(np.array(tw[ids[j:j+256]],copy=True)).to(device)
                opt.zero_grad(set_to_none=True);loss=(model(x)-x).square().mean();loss.backward();opt.step()
            model.eval();losses=[]
            with torch.inference_mode():
                for j in range(0,len(vw),256):
                    x=torch.from_numpy(np.array(vw[j:j+256],copy=True)).to(device)
                    losses.append(float((model(x)-x).square().mean()))
            v=float(np.mean(losses))
            if v<best-1e-7:best=v;state=copy.deepcopy(model.state_dict());wait=0
            else:wait+=1
            if wait>=3:break
        model.load_state_dict(state);model.eval()
        rv=residuals(model,xv,device,5);scale=np.maximum(rv.mean(0),1e-8)
        agg=lambda r:np.sort(r/scale,axis=1)[:,-3:].mean(1)
        th=float(np.quantile(agg(rv),.999));files=[];ys=[];ps=[]
        for i,(x,y) in enumerate(tests,1):
            p=np.r_[np.zeros(WINDOW-1,dtype=np.uint8),(agg(residuals(model,x,device))>=th).astype(np.uint8)]
            rg=lambda ar:etapr.File_IO.load_stream_2_range(ar.tolist(),0,1,True)
            res=tapr.compute(rg(y),rg(p),alpha=.5,theta=.5,delta=0)
            tf=2*res['TaR']*res['TaP']/max(1e-12,res['TaR']+res['TaP'])
            np.savez_compressed(D/f'tapr_{seed}_{i}.npz',pred=p)
            e=event_stats(y,p);m=etapr.evaluate_w_streams(y.tolist(),p.tolist(),theta_p=.5,theta_r=.1,delta=0.)
            files.append({'tapr_f1':float(tf),'tap':float(res['TaP']),'tar':float(res['TaR']),'file':i,'etapr_f1':float(m['f1']),'etapr_precision':float(m['eTaP']),
                          'etapr_recall':float(m['eTaR']),**e})
            ys.append(y[WINDOW-1:]);ps.append(p[WINDOW-1:])
        detected=sum(f['detected'] for f in files)
        delay=sum((f['mean_delay_s'] or 0)*f['detected'] for f in files)/detected if detected else None
        row={'seed':seed,'threshold':th,'point':metric(np.concatenate(ys),np.concatenate(ps)),
             'detected':detected,'attacks':sum(f['attacks'] for f in files),
             'missed':sum(f['missed'] for f in files),'mean_detected_delay_s':delay,
             'false_alarm_events':sum(f['false_alarm_events'] for f in files),
             'macro_etapr_f1':float(np.mean([f['etapr_f1'] for f in files])),'files':files}
        obj['runs'].append(row);DEST.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
        print(seed,'F1',round(row['point']['f1'],4),'events',detected,'/',row['attacks'],'delay',delay,flush=True)
    obj['status']='complete'
    obj['summary']={k:{'mean':float(np.mean([r[k] for r in obj['runs']])),
                       'sd':float(np.std([r[k] for r in obj['runs']],ddof=1))}
                    for k in ['detected','missed','mean_detected_delay_s','false_alarm_events','macro_etapr_f1']}
    obj['elapsed_seconds']=round(time.time()-t0,1)
    DEST.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(obj['summary'],ensure_ascii=False),flush=True)
if __name__=='__main__':main()
