import csv, collections, sys
rows=[r for r in csv.reader(open(sys.argv[1])) if len(r)>12 and r[0].isdigit()]
d={}
for r in rows:
    e=d.setdefault(r[0],{'n':r[4],'grid':r[8]}); e[r[12]]=float(r[14].replace(',',''))
ids=sorted(d,key=int); n=len(ids)//3   # 3 replays; take the last
last=ids[-n:]
agg=collections.defaultdict(lambda:[0,0.0,0.0])
for i in last:
    e=d[i]; nm=e['n'][:60]
    if 'cp_gemv' in nm: nm='cp_gemv '+e['grid']
    a=agg[nm]; a[0]+=1; a[1]+=e.get('dram__bytes_read.sum',0); a[2]+=e.get('gpu__time_duration.sum',0)
tot=sum(a[1] for a in agg.values()); print('kernels/replay',n,'total DRAM MB',round(tot/1e6,1))
for k,a in sorted(agg.items(),key=lambda kv:-kv[1][1])[:20]: print(f'{a[1]/1e6:8.1f} MB {a[0]:4d}x {a[2]/1e3:8.0f} us  {k}')
