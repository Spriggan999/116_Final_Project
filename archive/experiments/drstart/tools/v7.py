for m0 in [1.5, 2.0, 3.0]:
  for Tm in [2, 4, 8]:
    V[f'mult m{m0} T{Tm}'] = dict(cv=1, mode='mult', m0=m0, T1=Tm, T2=Tm + 0.01)
    V[f'mult m{m0} T{Tm} nu<15@(10,30)'] = dict(cv=1, mode='mult', m0=m0, T1=Tm, T2=Tm + 0.01, gate=(10, 30, 15, 10))
    V[f'mult m{m0} T{Tm} nu<20@(10,30)'] = dict(cv=1, mode='mult', m0=m0, T1=Tm, T2=Tm + 0.01, gate=(10, 30, 20, 10))
