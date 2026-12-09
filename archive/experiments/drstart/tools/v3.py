for s0 in [1.0, 1.3]:
    for T in [(1, 2), (2, 4), (3, 6), (4, 8), (6, 12)]:
        V[f'PF floorF s{s0} T{T}'] = dict(cv=1, pf=1, mode='floor', s0=s0, T1=T[0], T2=T[1])
        V[f'PF floorE s{s0} T{T}'] = dict(cv=1, pf=1, mode='floor', dir='est', s0=s0, T1=T[0], T2=T[1])
