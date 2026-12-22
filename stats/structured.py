"""Paired analysis of the additional structured report experiment."""
from reproduce import table, stat, exact, alpha, statistics, json
rows=table('structured.csv')
fields=['clarity','technical','action','fidelity']
assert len(rows)==len(set((x['pair'],x['rag'],x['judge']) for x in rows))==180
groups=[[[x for x in rows if int(x['rag'])==b and int(x['pair'])==i] for i in range(1,31)] for b in (0,1)]
assert all(len(g)==3 for cond in groups for g in cond)
sums=[[sum(int(x[k]) for x in g for k in fields[:3]) for g in cond] for cond in groups]
delta=[y-x for x,y in zip(*sums)]
res={'scores':[stat([v/9 for v in seq]) for seq in sums],'gain':stat([v/9 for v in sorted(delta)]),'p':exact(delta),
'alpha':{k:alpha([[int(x[k]) for x in g] for cond in groups for g in cond]) for k in fields},
'claims':[{k:sum(int(x[k]) for g in cond for x in g) for k in ['claims','unsupported']} for cond in groups]}
assert round(res['p'],6)==.007767
print(json.dumps(res,indent=2))

