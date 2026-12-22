import numpy as np,sys,time,json,subprocess,os
from pathlib import Path
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,accuracy_score,f1_score
D=Path(__file__).resolve().parent
W=D.parents[1]/'work'
P=D.parent/'TUBITAK_2209A_Tam_Proje'
sys.path.insert(0,str(P))
def calc(y,p):
 a,b,c,_=precision_recall_fscore_support(y,p,average='binary',zero_division=0)
 return dict(accuracy=float(accuracy_score(y,p)),precision=float(a),recall=float(b),f1=float(c),macro=float(f1_score(y,p,average='macro')),matrix=confusion_matrix(y,p,labels=[0,1]).tolist())
def save(path,d):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=1));tmp.replace(path);print(path.name,d.get('f1',''),flush=True)
def cool():
 if (D/'STOP').exists():raise SystemExit
 try:t=int(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],text=True).strip())
 except Exception:return
 if t>=76:
  while t>63:
   print('cooling',t,flush=True);time.sleep(20);t=int(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],text=True).strip())
