for s0 in [0.6, 0.8, 1.0]:
    for T in [(0.5, 1.5), (1, 2), (1, 3), (2, 3)]:
        V[f'floorF s{s0} T{T}'] = dict(cv=1, mode='floor', s0=s0, T1=T[0], T2=T[1])
        V[f'floorE s{s0} T{T}'] = dict(cv=1, mode='floor', dir='est', s0=s0, T1=T[0], T2=T[1])
