for s0 in [0.8, 1.0, 1.3]:
    for T in [(1, 2), (2, 3), (2, 4), (3, 5)]:
        V[f'cv s{s0} T{T}'] = dict(cv=1, mode='cv', s0=s0, T1=T[0], T2=T[1])
        V[f'floorF s{s0} T{T}'] = dict(cv=1, mode='floor', s0=s0, T1=T[0], T2=T[1])
        V[f'floorE s{s0} T{T}'] = dict(cv=1, mode='floor', dir='est', s0=s0, T1=T[0], T2=T[1])
