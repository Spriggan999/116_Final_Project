# mk32.py BASE TSPOS: 32-phase spec from an 8-phase BASE spec; group j gets ts(j+1) added to phase TSPOS[j] and acc rows
# given as "phase:rows" pairs per group (same in each group). Usage: python3 mk32.py "fin:4 ..." "6 6 7 7" "5:2 6:2"
import sys
base=[p.split(':') for p in sys.argv[1].split()]; pos=[int(x) for x in sys.argv[2].split()]
acc={int(k):int(v) for k,v in (x.split(':') for x in sys.argv[3].split())} if len(sys.argv)>3 else {}
out=[]
for j in range(4):
    for i,(sl,g) in enumerate(base):
        s=sl+(f'+ts{j+1}' if pos[j]==i else '')
        if s.startswith('-+'): s=s[2:]
        out.append(f'{s}:{g}:{acc.get(i,0)}')
print(' '.join(out))
