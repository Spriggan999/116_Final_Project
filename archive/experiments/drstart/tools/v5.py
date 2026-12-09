for T in [3, 4, 6]:
    for c in [0.5, 1.0]:
        V[f'retro T{T} c{c}'] = dict(retro=1, T=T, c=c)
        V[f'retro T{T} c{c} TA1'] = dict(retro=1, T=T, c=c, TA=1.0)
