import json,glob,os,sys
a='/var/tmp/realism-94445/goats/res/'+sys.argv[1]; b=sys.argv[2] if len(sys.argv)>2 else '/var/tmp/realism-94445/cheap/c6/res/mini_s3'
if '/' not in b: b='/var/tmp/realism-94445/goats/res/'+b
rows=[]
for f in glob.glob(a+'/*.json'):
    n=os.path.basename(f); v=json.load(open(f))['unaligned']
    try: r=json.load(open(b+'/'+n))['unaligned']
    except: r=float('nan')
    rows.append((v-r,v,r,n))
rows.sort(reverse=True)
for x in rows[:int(os.environ.get('N',20))]: print(f'{x[1]:7.2f} {x[2]:7.2f} {x[3]}')
