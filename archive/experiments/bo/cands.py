import sys, json, numpy as np
sys.path.insert(0, '.')
import bo
bo.MODEL = 'fast'
A = dict(SIG_PX=0.45, HUBER=0.57, OUT_PX=1.8, SIG_ACC=0.18, SIG_GYR=0.068, BIAS_FLOOR_G=1.1e-3, BIAS_FLOOR_A=5.2e-3, DPF_SIG=1.93, DPF_ADAPT=8.0, VP_K=1.2)
B = dict(bo.ref_params('fast')); B.update(HUBER=0.57*0.45/0.7, OUT_PX=1.8, SIG_ACC=0.18, BIAS_FLOOR_A=5.2e-3, DPF_SIG=1.93)   # same absolute Huber px, SIG_PX etc. at ref
C = {'A': A, 'B': B}
gp = bo.fit_gp(bo.read_log('fast'))
for n, p in C.items():
    mu, sd = bo.latent(gp, np.array([bo.to_x('fast', p)]))
    print(n, 'GP post dJ', round(mu[0] - bo.read_log('fast')[0]['J'], 4), 'sd', round(sd[0], 4), bo.flags_of('fast', p).split('-DDPF_ADAPT_LO=2.2')[1])
json.dump(C, open('/var/tmp/realism-94445/bo/cands.json', 'w'))
