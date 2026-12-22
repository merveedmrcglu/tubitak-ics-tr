from pathlib import Path
import os,json,sys,time,subprocess,socket,re,threading,requests,tempfile,html
from http.server import BaseHTTPRequestHandler,HTTPServer
os.chdir(Path(__file__).parent)
os.environ.update(HF_HUB_OFFLINE="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
P=Path('../TUBITAK_2209A_Tam_Proje').resolve()
def read(p):return json.loads(Path(p).read_text('utf8'))
def dump(x):return json.dumps(x,ensure_ascii=False)
def write(p,x):
 t=Path(p+'.tmp');t.write_text(dump(x),'utf8');t.replace(p)
def stop():return any(Path(n).exists() for n in ['STOP','STOP.txt'])
if stop():sys.exit('STOP')
clock=time.perf_counter;boot=clock()
import faiss,numpy as np
from sentence_transformers import SentenceTransformer
m=SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',device='cpu',local_files_only=True)

docs=read(P/'attck_ics_docs.json')
for d in docs:d.setdefault('description',d.get('description_tr'))
comp=read('components.json');labels=dict(i.split(' • ') for i in comp)

cards=[dict(row=x['row_index'],id=x['report_id']) for x in read(P/'morris_temporal_shap_evidence.json')['evidence_records_first_40_alerts'] if x['report_id'] in ['MORRIS-%02d'%i for i in range(1,31)]]
lookup={x['row']:x['id'] for x in cards};alarms={}
for line in open('Ana_Alarm_Kanitlari.jsonl',encoding='utf8'):
 e=json.loads(line)
 if e['row_index'] in lookup:alarms[lookup[e['row_index']]]=line
assert len(alarms)==len(cards)==30
def num(x):return (format(x,'.4g') if 0<abs(x)<0.00001 else format(x,'.5f').rstrip('0').rstrip('.')).replace('.',',')
def label(f):
 k,_,d=f.partition('__');a=labels[k]
 if not d:return a
 t,n=re.fullmatch(r'([a-z]+)(\d+)',d).groups()
 return a+' • '+('bir önceki kayda göre fark' if t=='delta' else 'son '+n+' kayıt '+dict(range='aralığı',std='standart sapması',mean='ortalaması')[t])
import random
D=Path('Ek_Dogrulama')
preds=read(D/'input.json')
terms_def={'T0831':'Denetim davranışında manipülasyon','T0836':'Süreç parametresinin veya hedef ayarının değiştirilmesi','T0814':'Hizmet engelleme, erişilebilirlik kaybı','T0846':'Uzak sistem keşfi, farklı cihaz adreslerinin taranması','T1692.001':'Yetkisiz komut mesajı, durum komutu veya işlev kodu enjeksiyonu','T1692.002':'Sahte raporlama mesajı, basit veya karmaşık sahte yanıt','T0886':'Uzak servis kullanımı','T0859':'Geçerli hesapların kötüye kullanımı'}
assert set(terms_def)==set(x['id'] for x in docs)
kb=[dict(x,definition=terms_def[x['id']]) for x in docs]
v=m.encode([x['definition'] for x in kb],normalize_embeddings=True).astype('float32')
kbidx=faiss.IndexFlatIP(v.shape[1]);kbidx.add(v)
jobs=[(x['id'],flag) for x in cards for flag in (False,True)]
random.Random(2209).shuffle(jobs)
def report(job):
 rid,rag=job
 t=clock();e=json.loads(alarms[rid]);fields=e['top5'];info=preds[str(e['row_index'])]
 names=[label(f['feature']) for f in fields]
 candidates=[];terms=[]
 if rag:
  v=m.encode([info['name']],normalize_embeddings=True).astype('float32')
  _,ids=kbidx.search(v,3)
  candidates=[kb[i] for i in ids[0]]
 t1=clock()
 def fact(f):
  val='ölçüm eksik, model girdisi '+num(f['model_input']) if f['imputed'] or f['observed'] is None else 'kayıt '+num(f['observed'])
  return label(f['feature'])+' • '+val+', normal eğitim medyanı '+num(f['expected'])+', SHAP '+num(f['shap_contribution_log_odds'])
 facts=[fact(f) for f in fields]

 keys=[f['feature'].split('__')[0] for f in fields[:2]]
 def control(k):
  name=labels[k]
  if k=='pressure measurement':return 'Basınç değerlerini aynı andaki pompa ve vana durumlarıyla karşılaştırın. Sıfır veya boş kayıt varsa sensör günlüğünden doğrulayın.'
  if k=='function':return 'İşlem kodunu aynı istek ve yanıt çiftindeki kodlarla karşılaştırın. Uyuşmazlık varsa paket zamanlarını not edin.'
  if k=='length':return 'Aynı işlem koduyla aynı yönde gönderilen mesajların boyutlarını karşılaştırın. Fark varsa ilgili istek ve yanıtı birlikte inceleyin.'
  if k in ('pump','system mode','solenoid'):return 'Pompa durumunu çalışma modu geçmişiyle zaman sırasına göre eşleştirin. Geçiş varsa aynı andaki operatör kaydını kontrol edin.'
  return name+' ayarının önceki ve sonraki kayıtlarını karşılaştırın. Değişim varsa saatini onaylı ayar günlüğüyle eşleştirin.'
 checks=list(dict.fromkeys(control(k) for k in keys))
 contextual={1:'İlgili yanıtı aynı zamandaki sensör günlüğü ve özgün istekle karşılaştırın.',2:'Yanıt dizisinin zamanlarını ve değerlerini bağımsız süreç günlüğüyle karşılaştırın.',3:'Durum komutunun zamanını ve hedefini onaylı işlem kayıtlarıyla karşılaştırın.',4:'Ayar geçmişini yetkilendirilmiş parametre değişikliği kaydıyla karşılaştırın.',5:'İstek ve yanıt işlem kodlarını izin verilen işlev listesiyle karşılaştırın.',6:'Yanıt süreleri ve bağlantı kesintilerini bakım takvimiyle karşılaştırın.',7:'Hedef cihaz çeşitliliğini yetkili envanter tarama kayıtlarıyla karşılaştırın.',0:'Aynı zaman aralığındaki işletme kaydını kontrol ederek yanlış alarm olasılığını değerlendirin.'}
 checks.insert(0,contextual[info['group']])
 opts=['Belirsiz']+sorted(terms_def) if info['group']!=0 else ['Belirsiz']
 choices=[opts,checks]
 grammar='root ::= '+' " | " '.join('('+' | '.join(dump(str(j+1)) for j in range(len(row)))+')' for row in choices)
 prompt='Tahmin: '+info['name']+'. '+names[0]+' ve '+names[1]+'. '+str(list(enumerate(opts,1)))+' '+str(list(enumerate(checks,1)))+' '+ ' '.join(d['id']+' '+d['definition'] for d in candidates)
 data={'temperature':0,'max_tokens':24,'seed':2026,'grammar':grammar,'messages':[{'role':'system','content':'/no_think\nGaz hattı için tahmine en uygun ATT&CK adayının ve güvenli kayıt kontrolünün sıra numaralarını seç. Kanıt yetersizse belirsiz. Sadece iki numara.'},{'role':'user','content':prompt}]}
 a=session.post(url+'/v1/chat/completions',json=data,timeout=85)
 if not a.ok:raise RuntimeError(a.text[:500])
 res=a.json();u=res['choices'][0];raw=u['message']['content'].strip();sel=[row[int(x)-1] for row,x in zip(choices,raw.split(' | '))]
 assert u['finish_reason']=='stop' and len(sel)==2 and all(k in opts for k,opts in zip(sel,choices)),raw
 t2=clock()
 code,action=sel
 doc=next((d for d in candidates if d['id']==code),None)
 b=0
 def describe(f):
  k,_,d=f['feature'].partition('__')
  n=labels[k]
  if d:
   stat,w=re.fullmatch(r'([a-z]+)([0-9]+)',d).groups()
   n+=', '+('önceki kayda göre fark' if stat=='delta' else 'son '+w+' kayıtta '+dict(mean='ortalama',range='en yüksek ve en düşük değer farkı',std='standart sapma')[stat])
  if f['observed'] is None or f['imputed']:obs='ölçüm eksik, modele verilen değer '+num(f['model_input'])
  else:obs=num(f['observed'])
  value=f['shap_contribution_log_odds']
  return n+' • '+obs+' (normal eğitim medyanı '+num(f['expected'])+'). Bu özellik model puanını '+('artırdı' if value>0 else 'azalttı' if value<0 else 'değiştirmedi')+' (SHAP '+num(value)+').'
 technique='Belirsiz. Bu alarmdan teknik adı doğrulanamadı.' if code=='Belirsiz' else code+' araştırılacak adaydır. Ek kayıtla doğrulanmalıdır.'
 if doc:technique+=' '+doc['definition']+'.'
 ref=doc
 window=max([int(re.search(r'([0-9]+)$',f['feature'])[1]) for f in fields[:2] if '__' in f['feature']]+[1])
 when='Bu kayıtla biten son '+str(window)+' kaydı inceleyin. ' if window>=5 else 'Alarm saatine ait kayıtları açın. '
 parts=['Model puanı '+num(e['attack_probability'])+', karar sınırı '+num(e['decision_threshold'])+'. Yardımcı modelin sınıf tahmini • '+info['name']+'.','Gaz hattı • '+' ve '.join(dict.fromkeys(labels[k] for k in keys))+'. İşlem kodu '+str(e['function_code'])+'.',technique,describe(fields[0])+chr(10)+describe(fields[1]),'Saldırı doğrulanmadı. İki modelin kararı farklı olabilir. SHAP yalnız alarm puanına katkıyı gösterir.',when+action]
 return dict(id=rid,rag=rag,row=e['row_index'],time=e['time'],parts=parts,source=ref,docs=candidates,raw=raw,code=code,aux=info,facts=facts,search=t1-t,generation=t2-t1,seconds=clock()-t,tokens=res['usage']['completion_tokens'])
titles=['Özet','Süreç ve bileşen','ATT&CK for ICS','Alarm kanıtları','Güven','İlk kontrol']
def card(r):
 esc=html.escape
 return '<article><h2>'+r['id']+' · Kayıt '+str(r['row'])+'</h2>'+''.join('<b>'+l+'</b><p>'+esc(v)+'</p>' for l,v in zip(titles,r['parts']))+'<small>Arama sonucu, tanı değildir • '+esc(', '.join(x['id'] for x in r['docs']) or 'Yok')+' • SHAP katkıları logaritmik olasılık oranı ölçeğindedir.</small></article>'
style='<style>body{font:17px/1.35 Segoe UI;background:#edf3f8;color:#18324c;margin:20px auto;max-width:960px}article{font-size:16px;background:white;padding:18px 28px;border-top:5px solid #147565;margin-bottom:20px}b{color:#14675b}p{white-space:pre-line;margin:2px 0 9px}h2{margin:3px 0 14px}small{color:#526679}</style>'
page='<!doctype html><meta charset="utf-8">'+style+'''<main></main><script>
async function run(){
while(true){
let ready=await fetch('/next');if(!ready.ok)return;
let start=performance.now(),r=await fetch('/alarm');if(!r.ok)return;
let el=document.querySelector('main');el.innerHTML=await r.text();
if(el.querySelectorAll('p').length!==6)throw Error();
el.getBoundingClientRect();await new Promise(f=>requestAnimationFrame(()=>requestAnimationFrame(f)));
let ms=performance.now()-start;let ack=await fetch('/shown?ms='+ms);if(!ack.ok)return;
}}run()</script>'''
out='Ek_Dogrulama/paired.json'
results=read(out) if Path(out).exists() else []
assert [(x['id'],x['rag']) for x in results]==jobs[:len(results)]
pending=None;end=False
class UI(BaseHTTPRequestHandler):
 def log_message(self,*a):pass
 def send(self,s='',status=200):
  d=s.encode();self.send_response(status);self.send_header('Content-Type','text/html;charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(d)));self.end_headers();self.wfile.write(d)
 def do_GET(self):
  global pending,end
  try:
   if self.path=='/':return self.send(page)
   if self.path=='/next':
    if len(results)>=60 or stop():end=True;return self.send('',410)
    while int(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],text=True).strip())>=73:
     if stop():end=True;return self.send('',410)
     time.sleep(12)
    return self.send()
   if self.path=='/alarm':
    pending=report(jobs[len(results)]);return self.send(card(pending))
   if self.path.startswith('/shown?ms='):
    pending['ui_seconds']=float(self.path.split('=')[1])/1000
    results.append(pending);write(out,results);print(len(results),pending['ui_seconds'],pending['raw'],flush=True);pending=None
    return self.send()
   self.send('',404)
  except Exception:
   import traceback
   traceback.print_exc();end=True;self.send('',500)
with HTTPServer(('127.0.0.1',0),UI) as http:
 http.timeout=90
 runtime=P/'local_llm_runtime'
 with socket.socket() as sock:
  sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
 binary=Path('vk13170/llama-server.exe').resolve()
 devices=subprocess.check_output([str(binary),'--list-devices'],stderr=subprocess.STDOUT,text=True)
 device=next(l.strip().split(':')[0] for l in devices.splitlines() if 'NVIDIA' in l and 'Vulkan' in l)
 server=subprocess.Popen([str(binary),'--device',device,'-ngl','18','-m',str(runtime/'models/Qwen3-8B-Q4_K_M.gguf'),'-c','2048','-np','1','-b','128','-ub','64','-t','3','--host','127.0.0.1','--port',str(port)],creationflags=subprocess.CREATE_NO_WINDOW)
 url=f'http://127.0.0.1:{port}';session=requests.Session();session.trust_env=False;edge=None
 try:
  for _ in range(180):
   if server.poll()!=None:raise RuntimeError('server')
   try:
    if session.get(url+'/health',timeout=2).ok:break
   except requests.RequestException:pass
   time.sleep(1)
  else:raise RuntimeError('startup')
  write('Ek_Dogrulama/startup.json',clock()-boot);print('startup',clock()-boot,flush=True)
  edge=subprocess.Popen([r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe','--headless=new','--disable-gpu','--no-first-run','--disable-background-networking','--user-data-dir='+tempfile.mkdtemp(prefix='ics_qwen_'),'--window-size=1280,1100','http://127.0.0.1:'+str(http.server_port)],creationflags=subprocess.CREATE_NO_WINDOW)
  while not end and edge.poll()==None:http.handle_request()
 finally:
  if edge and edge.poll()==None:edge.terminate()
  server.terminate();server.wait()

if len(results)!=60:raise SystemExit(1)
