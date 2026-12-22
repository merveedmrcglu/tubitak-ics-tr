from __future__ import annotations
import copy,json,random,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score,confusion_matrix,precision_recall_fscore_support
from sklearn.preprocessing import MinMaxScaler
ROOT=Path(__file__).resolve().parents[2]; DATA=ROOT/'work'/'hai-dataset'/'hai-21.03'; OUT=ROOT/'outputs'/'TUBITAK_2209A_Tam_Proje'
SEEDS=list(range(2026,2036)); WINDOW=60; TRAIN_STEP=10; BATCH=512; MAX_EPOCHS=10; HIDDEN=32

def seed_all(s): random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.set_num_threads(4)
def get_features(d): return [c for c in d.columns if c.lower()!='time' and c not in {'attack','attack_P1','attack_P2','attack_P3'}]
def windows(x,step):
 n=1+(len(x)-WINDOW)//step
 return np.lib.stride_tricks.as_strided(x,shape=(n,WINDOW,x.shape[1]),strides=(step*x.strides[0],x.strides[0],x.strides[1]),writeable=False)
class LSTMAE(nn.Module):
 def __init__(self,n,h=HIDDEN):
  super().__init__();self.encoder=nn.LSTM(n,h,batch_first=True);self.decoder=nn.LSTM(h,h,batch_first=True);self.out=nn.Linear(h,n)
 def forward(self,x):
  _,(hidden,_)=self.encoder(x); z=hidden[-1].unsqueeze(1).expand(-1,x.shape[1],-1); d,_=self.decoder(z);return self.out(d)
def fit(train_w,val_w,seed):
 seed_all(seed); model=LSTMAE(train_w.shape[-1]);opt=torch.optim.Adam(model.parameters(),lr=1e-3);lossfn=nn.MSELoss()
 tx=torch.from_numpy(np.ascontiguousarray(train_w,dtype=np.float32));vx=torch.from_numpy(np.ascontiguousarray(val_w,dtype=np.float32));loader=DataLoader(TensorDataset(tx),batch_size=BATCH,shuffle=True)
 best=float('inf');state=None;wait=0;history=[]
 for e in range(1,MAX_EPOCHS+1):
  model.train();tot=0;n=0
  for (xb,) in loader:
   opt.zero_grad(set_to_none=True);loss=lossfn(model(xb),xb);loss.backward();opt.step();tot+=float(loss.detach())*len(xb);n+=len(xb)
  model.eval();vl=[]
  with torch.inference_mode():
   for j in range(0,len(vx),BATCH):
    xb=vx[j:j+BATCH];vl.append(float(lossfn(model(xb),xb)))
  val=float(np.mean(vl));history.append({'epoch':e,'train_mse':tot/n,'normal_validation_mse':val});print(f'  seed {seed} epoch {e}: train={tot/n:.6f} val={val:.6f}',flush=True)
  if val<best-1e-7:best=val;state=copy.deepcopy(model.state_dict());wait=0
  else:
   wait+=1
   if wait>=3:break
 model.load_state_dict(state);model.eval();return model,history
@torch.inference_mode()
def score(model,x):
 w=windows(x,1);tw=torch.from_numpy(np.ascontiguousarray(w,dtype=np.float32));out=[]
 for j in range(0,len(tw),BATCH):
  xb=tw[j:j+BATCH];rec=model(xb);out.append(torch.mean((rec[:,-1,:]-xb[:,-1,:])**2,dim=1).numpy())
 raw=np.concatenate(out);return np.r_[np.repeat(raw[0],WINDOW-1),raw][:len(x)]
def metric(y,p):
 pr,re,f,_=precision_recall_fscore_support(y,p,average='binary',zero_division=0);tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
 return {'accuracy':float(accuracy_score(y,p)),'precision':float(pr),'recall':float(re),'f1':float(f),'false_alarms':int(fp),'missed_attack_rows':int(fn),'tn_fp_fn_tp':[int(tn),int(fp),int(fn),int(tp)]}
