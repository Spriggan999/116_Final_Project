import math, sys
FMAX=2.4e10; FMIN=1.0; EMIN=1e-3; EREF=9.587445096172042
BASE=[(81,7.9895),(113,5.8889),(4.19e5,1.237),(1.80e6,0.704)]
def area(f,a):
    f=max(f,FMIN); a=max(a,EMIN); c=EREF; steps=[(FMIN,c)]
    for bf,be in sorted(BASE):
        if be<c: steps.append((bf,be)); c=be
    steps.append((FMAX,None)); tot=0
    for (f0,c),(f1,_) in zip(steps,steps[1:]):
        lo=max(f0,f)
        if lo<f1 and c>a: tot+=math.log(f1/lo)*math.log(c/a)
    return tot
if __name__=='__main__':
    for x in sys.argv[1:]:
        f,a=map(float,x.split('@')); print(f'{a} m @ {f:.3g}: area {area(f,a):.3f}')
