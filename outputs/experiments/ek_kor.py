from pathlib import Path
import csv,json,random,hashlib
D=Path('Ek_Dogrulama');F=D/'Kor';F.mkdir(exist_ok=True)
def save(p,h,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f,delimiter=';');w.writerow(h);w.writerows(rows)
def dump(a):return json.dumps(a,ensure_ascii=False)
data=json.loads((D/'paired.json').read_text('utf8'))
assert len(data)==len(set((x['id'],x['rag']) for x in data))==60
assert all(len(x['parts'])==6 and all(x['parts']) and x['ui_seconds']>=x['seconds'] and (len(x['docs'])==3 if x['rag'] else x['docs']==[]) for x in data)
random.Random(2088).shuffle(data)
k={f'E{i:02d}':x for i,x in enumerate(data,1)}
(D/'anahtar.json').write_text(dump({c:[x['id'],int(x['rag'])] for c,x in k.items()}),'utf8')
for j in range(1,4):
 arr=list(k);random.Random(202600+j).shuffle(arr)
 rows=[]
 for c in arr:
  x=k[c]
  rows.append({'kod':c,'kanit':x['facts'][:2],'sinif_tahmini':x['aux']['name'],'metin':x['parts']})
 (F/f'k{j}.jsonl').write_text('\n'.join(map(dump,rows)),'utf8')
 save(F/f'Uzman_{j}.csv',['Kod','Kanıt','Yardımcı tahmin','Metin','Açıklık','Doğruluk','Uygulanabilirlik','Gerekçe'],[[r['kod'],' / '.join(r['kanit']),r['sinif_tahmini'],' '.join(r['metin']),'','','',''] for r in rows])
print(len(k))
