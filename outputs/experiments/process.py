from base import *
"""Morris process-only LSTM-AE, chronological H1 comparison, ten seeds.

Each packet is scored from a 60-second causal grid. No network fields enter
the process model. Training and threshold selection use normal windows only.
"""
from pathlib import Path
import copy,json,time
import numpy as np
import pandas as pd
import torch
from scipy.io import arff
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
    accuracy_score, f1_score, roc_auc_score, average_precision_score)
from scipy.stats import wilcoxon
from hai_lstm_ae_full_strict_10seed import LSTMAE

OUT=Path(__file__).resolve().parent
DATA=OUT.parents[1]/'work/morris/IanArffDataset.arff'
PROCESS=['setpoint','gain','reset rate','deadband','cycle time','rate','system mode',
         'control scheme','pump','solenoid','pressure measurement']
DEST=OUT/'process.json'
def metrics(y,p,score):
    pr,re,f,_=precision_recall_fscore_support(y,p,average='binary',zero_division=0)
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return {'accuracy':float(accuracy_score(y,p)),'attack_precision':float(pr),'attack_recall':float(re),
            'attack_f1':float(f),'macro_f1':float(f1_score(y,p,average='macro',zero_division=0)),
            'roc_auc':float(roc_auc_score(y,score)),'pr_auc':float(average_precision_score(y,score)),
            'confusion_matrix':{'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)}}
def main():
    t0=time.time();torch.set_num_threads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    raw,_=arff.loadarff(DATA);df=pd.DataFrame(raw)
    df=df.sort_values('time',kind='mergesort').reset_index(drop=True)
    ts=pd.to_numeric(df['time']).to_numpy(np.float64)
    y=(df['binary result'].astype(str).str.strip()=='1').to_numpy(np.uint8)
    x=df[PROCESS].apply(pd.to_numeric,errors='coerce')
    n=len(df);a=int(.70*n);b=int(.85*n)
    med=x.iloc[:a].loc[y[:a]==0].median().fillna(0)
    x=x.ffill().fillna(med).to_numpy(np.float32)
    sc=MinMaxScaler().fit(x[:a][y[:a]==0])
    x=np.clip(sc.transform(x),0,1).astype(np.float32)
    # Earlier grid points use the last packet at or before that time.
    grid=ts[:,None]-np.arange(59,-1,-1)[None,:]
    ix=(np.searchsorted(ts,grid,side='right')-1).clip(0,n-1).astype(np.int32)
    ix[:,-1]=np.arange(n,dtype=np.int32)  # preserve order for timestamp ties
    prefix=np.r_[0,np.cumsum(y,dtype=np.int64)]
    normal=(prefix[np.arange(n)+1]-prefix[ix[:,0]]==0)&(ts-ts[0]>=59)
    train=np.flatnonzero(normal & (np.arange(n)<a))[::10]
    valid=np.flatnonzero(normal & (np.arange(n)>=a)&(np.arange(n)<b))
    test=np.arange(b,n)
    xt=torch.from_numpy(x).to(device)
    def batch(ids):
        return xt[torch.from_numpy(ix[ids].astype(np.int64)).to(device)]
    @torch.inference_mode()
    def scores(model,ids):
        out=[]
        for j in range(0,len(ids),256):
            xb=batch(ids[j:j+256]);out.append((model(xb)[:,-1]-xb[:,-1]).square().mean(1).cpu().numpy())
        return np.concatenate(out)
    obj=json.loads(DEST.read_text(encoding='utf8')) if DEST.exists() else {
        'status':'running','dataset':'Morris New Gas Pipeline','split':'chronological 70/15/15',
        'features':PROCESS,'window_seconds':60,'train_stride_packets':10,
        'threshold':'q999 normal validation windows','device':str(device),'seeds':list(range(2026,2036)),
        'notes':['Causal 1 Hz grid per packet, last observation carried forward.',
                 'Training windows contain no attack labels; scale fitted on normal training rows.',
                 'Process values may be carried across packet boundaries. No network fields used.',
                 'Exploratory additional experiment on a previously inspected test period.'],
        'runs':[]}
    assert y.sum()==60048
    for seed in obj['seeds']:
        if any(r['seed']==seed for r in obj['runs']):continue
        cool();torch.manual_seed(seed);rng=np.random.default_rng(seed)
        model=LSTMAE(len(PROCESS)).to(device);opt=torch.optim.Adam(model.parameters(),lr=.001)
        best=float('inf');state=None;wait=0
        for epoch in range(1,11):
            model.train();order=rng.permutation(train)
            for j in range(0,len(order),256):
                xb=batch(order[j:j+256]);opt.zero_grad(set_to_none=True)
                loss=(model(xb)-xb).square().mean();loss.backward();opt.step()
            model.eval()
            # Deterministic normal validation subsample for early stopping.
            val=float(np.mean(scores(model,valid[::10])))
            if val<best-1e-7:best=val;state=copy.deepcopy(model.state_dict());wait=0
            else:wait+=1
            if wait>=3:break
        model.load_state_dict(state);model.eval()
        th=float(np.quantile(scores(model,valid),.999))
        prob=scores(model,test);pred=(prob>th).astype(np.uint8)
        m=metrics(y[test],pred,prob)
        vs=np.arange(a,b)
        np.savez(D/f'lstm_{seed}.npz',v=scores(model,vs),t=prob)

        obj['runs'].append({'seed':seed,'epochs':epoch,'normal_val_last_mse':best,'threshold':th,'test':m})
        DEST.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
        print(seed,'macro F1',round(m['macro_f1'],4),'attack F1',round(m['attack_f1'],4),flush=True)

    obj['status']='complete'
    DEST.write_text(json.dumps(obj,indent=1))
if __name__=='__main__':main()
