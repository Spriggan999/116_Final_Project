from summ import parse
import sys
G={'s3 rooms':['s3-dev','s3-test'],'s3 wh':['s3-warehouse-dev','s3-warehouse-test'],'s3 forest':['s3-forest-dev','s3-forest-test'],'s4 big':['s4-warehouse','s4-forest'],'stage-2 test':['agile-hard-test','agile-xfast-test','fresh-hard','fresh-xfast','heldout','test2-hard','test2-xfast']}
def row(d,i):
    L=[s for s in d if '-L' in s]; out=[]
    for g,sets in list(G.items())+[('L',L)]:
        n=sum(d[s][0] for s in sets); m=sum(d[s][0]*d[s][i] for s in sets)/n; out.append('%.2f'%m)
    return out
cols=[('const_pos','fe_const.txt',2),('cheap_yaw','fe_lf.txt',1),('cheap2_lean','fe_lf.txt',2),('cheap2_lean_ts','fe_lfb4a2x.txt',2),('cheap2_lean_ts03','fe_lfe.txt',2),('ts03split','fe_lfe4c16.txt',2),('cheap_gp','fe_gpc_a.txt',1),('cheap2_gpc','fe_gpc_a.txt',2)]
print('| set |'+'|'.join(c[0] for c in cols)+'|')
R=[row(parse(f),i) for _,f,i in cols]
names=list(G)+['L-levels']
for j,nm in enumerate(names): print(f'| {nm} |'+'|'.join(r[j] for r in R)+'|')
