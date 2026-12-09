for s0 in [0.8, 1.0]:
  for T in [(1, 2), (2, 3), (2, 4)]:
    for NT in [15, 20]:
      for G in [(5, 20), (10, 30)]:
        V[f'gF s{s0} T{T} nu<{NT}@{G}'] = dict(cv=1, mode='floor', s0=s0, T1=T[0], T2=T[1], gate=(G[0], G[1], NT, 10))
        V[f'gE s{s0} T{T} nu<{NT}@{G}'] = dict(cv=1, mode='floor', dir='est', s0=s0, T1=T[0], T2=T[1], gate=(G[0], G[1], NT, 10))
