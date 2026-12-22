from pathlib import Path
import json, numpy as np, csv
D=Path('Ek_Dogrulama')
rows=[json.loads(l) for l in open('Ana_Alarm_Kanitlari.jsonl',encoding='utf8')]
assert len(rows)==len(set(r['row_index'] for r in rows))==9006
alerts=np.array([r['row_index'] for r in rows])
codes=['Belirsiz','T1692.002','T1692.002','T1692.001','T0836','T1692.001','T0814','T0846']
names=['normal','basit sahte yanıt','karmaşık sahte yanıt','durum komutu enjeksiyonu','parametre komutu enjeksiyonu','işlev kodu enjeksiyonu','hizmet engelleme','uzak sistem keşfi']
def estimate(s):
 prob=np.load(D/f'aux_{s}.npz')['test']
 assert prob.shape==(41195,8) and np.allclose(prob.sum(axis=1),1)
 return prob[alerts-233433]
if __name__=='__main__':
 with open('../../work/morris/IanArffDataset.arff',encoding='latin1') as src:
  for l in src:
   if l.strip().lower()=='@data':break
  raw=[r.strip().split(',') for r in src if r.strip()]
 raw.sort(key=lambda r:float(r[-4]))
 assert int(.85*len(raw))==233433 and all(abs(float(raw[i][-4])-float(r['time']))<.00001 for i,r in zip(alerts,rows))
 y=np.array([int(raw[i][-2]) for i in alerts])
 sel=[x['row_index'] for x in json.loads(Path('../TUBITAK_2209A_Tam_Proje/morris_temporal_shap_evidence.json').read_text('utf8'))['evidence_records_first_40_alerts'] if x['report_id'] in ['MORRIS-%02d'%i for i in range(1,31)]]
 chosen=np.isin(alerts,sel);assert chosen.sum()==30
 m=['Normal','NMRI','CMRI','MSCI','MPCI','MFCI','DoS','Recon']
 ref={r['Morris_kategori']:[t.strip() for t in r['aday_ATTCK_ID'].split(';')] for r in csv.DictReader(open('../TUBITAK_2209A_Tam_Proje/Morris_ATTCK_Aday_Esleme.csv',encoding='utf-8-sig'))}
 def score(pred,idx):
  pos=idx&(y>0);neg=idx&(y==0)
  match=np.array([codes[c] in ref.get(m[k],[]) for c,k in zip(pred,y)])
  return [int(pos.sum()),int(match[pos].sum()),float(match[pos].mean()),int(neg.sum()),int((pred[neg]>0).sum()),float((pred[neg]>0).mean()),float((pred[pos]==y[pos]).mean())]
 summary=[]
 for s in range(2026,2036):
  prob=estimate(s);c=prob.argmax(axis=1)
  summary.append([s,*score(c,chosen),*score(c,~chosen)])
  if s==2026:
   out={str(i):dict(group=int(k),name=names[k],support=float(p[k])) for i,k,p in zip(alerts,c,prob) if i in sel}
   (D/'input.json').write_text(json.dumps(out,ensure_ascii=False),'utf8')
   print('classes',[(m[j],int((y==j).sum()),int((c[y==j]==j).sum())) for j in range(8)])
   print(summary[-1])
   (D/'class_matrix.json').write_text(json.dumps([[int(((y==j)&(c==k)).sum()) for k in range(8)] for j in range(8)]))
 (D/'aux_summary.json').write_text(json.dumps(summary),'utf8')
 print(np.array(summary)[:,[3,6,10,13]].mean(axis=0))
