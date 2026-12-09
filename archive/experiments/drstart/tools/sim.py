"""Offline simulation of wrapper-level DR start / handover on kept C outputs.
Each variant: dict of params -> new output positions for frames [0, NH) ; afterwards p_est + offset (frozen)."""
import numpy as np
from drlib import *
G = 9.81

def prep(r):
    if 'pg' in r: return r
    gt, ft, imu, Rci, tci = feed(r['feed']); s = r['skip']; h = r['h']; n = len(h)
    pg, _ = rebased_gt(gt, s); r['pg'] = pg[:120]
    blocks = imu_rows(ft, imu, s, n)
    r['f'] = np.array([b[:, 1:4].mean(0) if len(b) else np.zeros(3) for b in blocks])     # frame-mean specific force (imu)
    r['w'] = np.array([b[:, 4:7].mean(0) if len(b) else np.zeros(3) for b in blocks])
    r['dt'] = np.r_[0.05, np.diff(ft[s:s + n])]
    a0 = blocks[0][:, 1:4]; r['jit'] = np.mean(np.linalg.norm(a0 - a0.mean(0), axis=1)); r['a0'] = a0.mean(0)
    r['Rci'] = Rci; r['Re'] = q2m(h[:, 3:7]); r['ve'] = np.einsum('nij,nj->ni', r['Re'], h[:, 7:10])
    return r

def rmse(r, pout):
    """unaligned rmse: pout covers frames [0, K<=120); frames K..119 = p_est + off; frames >= 120 from stored error stats."""
    pg, pe = r['pg'], r['h'][:, :3]; K = len(pout); assert K <= 120
    off = pout[-1] - pe[K - 1]
    e1 = ((pout - pg[:K]) ** 2).sum() + ((pe[K:] + off - pg[K:120]) ** 2).sum()
    n2 = r['N'] - 120; e2 = r['s2'] + 2 * off @ r['s1'] + n2 * off @ off
    return np.sqrt((e1 + e2) / r['N'])

def run_variant(r, P):
    """P: v0 ('fwd'|'true'|'est'|'zero'), s0, grav ('f0'|'avg'|'true'), gN (frames of running avg), lam (per-frame velocity
    correction gain toward estimator, possibly schedule), T1, T2 (s), mode ('fade'|'off')."""
    r = prep(r); h = r['h']; NH = len(h); Rci = r['Rci']
    T1, T2 = P.get('T1', 2.0), P.get('T2', 4.0); K = min(NH, int(T2 * 20) + 2)
    if r['jit'] <= P.get('jit', 1.0): return r['un'], False
    pe = h[:, :3]; Re = r['Re']; ve = r['ve']
    fc = np.einsum('nij,jk,nk->ni', Re, Rci, r['f'])         # specific force in c0 (est rotation)
    g0 = -G * Rci @ r['a0'] / np.linalg.norm(r['a0'])
    if P.get('v0') == 'true': v = np.gradient(r['pg'][:4], 0.05, axis=0)[0].copy()
    elif P.get('v0') == 'fwd': v = np.array([0, 0, P.get('s0', 1.0)])
    elif P.get('v0') == 'zero': v = np.zeros(3)
    else: v = ve[0].copy()
    g = g0; p = pe[0].copy(); out = [p.copy()]; sf = fc[0].copy(); nf = 1
    lam = P.get('lam', 0.0); lt = P.get('lamT', 0.0)
    for k in range(1, K):
        dt = r['dt'][k]
        sf = sf + fc[k]; nf += 1
        if P.get('grav') == 'avg':
            if nf <= P.get('gN', 40): g = -G * sf / np.linalg.norm(sf)
        else: g = g0
        gg = g
        a = fc[k] + gg
        v = v + a * dt
        t = k * 0.05
        l = lam * min(1.0, t / lt) if lt > 0 else lam
        v = v + l * (ve[k] - v)
        w = 1.0 if t <= T1 else (0.0 if t >= T2 else (T2 - t) / (T2 - T1))
        p = p + w * v * dt + (1 - w) * (pe[k] - pe[k - 1])
        out.append(p.copy())
    return rmse(r, np.array(out)), True

def run_cv(r, P):
    """Heading-following start model (gyro only): until T1 the output moves with velocity vm = mix of the estimator velocity
    and a nose-first prior s0 * (camera forward in c0); faded to estimator increments over T1..T2; then offset frozen.
    mode 'cv'   : vm = s0 * fwd_k
         'floor': vm = ve + max(0, s0 - |ve|) * dir   (dir = fwd_k or unit(ve) if P['dir']=='est')
         'scale': vm = ve * min(smax, s0 / max(|ve|, eps))  (estimator direction, speed floor s0 by scaling)"""
    r = prep(r); h = r['h']; NH = len(h)
    T1, T2 = P.get('T1', 2.0), P.get('T2', 4.0); K = min(NH, int(T2 * 20) + 2)
    if r['jit'] <= P.get('jit', 1.0): return r['un'], False
    pe = h[:, :3]; Re = r['Re']; ve = r['ve']; s0 = P.get('s0', 1.0); mode = P.get('mode', 'cv')
    p = pe[0].copy(); out = [p.copy()]
    for k in range(1, K):
        dt = r['dt'][k]; t = k * 0.05; fw = Re[k][:, 2]
        if mode == 'cv': vm = s0 * fw
        elif mode == 'floor':
            sp = np.linalg.norm(ve[k]); d = fw if P.get('dir', 'fwd') == 'fwd' else (ve[k] / sp if sp > 1e-6 else fw)
            vm = ve[k] + max(0.0, s0 - sp) * d
        elif mode == 'mult': vm = ve[k] * (1 + (P['m0'] - 1) * max(0.0, 1 - t / T1))
        else:
            sp = np.linalg.norm(ve[k]); vm = ve[k] * min(P.get('smax', 4.0), max(1.0, s0 / max(sp, 1e-6)))
        w = 1.0 if t <= T1 else (0.0 if t >= T2 else (T2 - t) / (T2 - T1))
        if P.get('pf'):   # position fade: prior trajectory integrated from the start, output blended toward p_est
            pp = (pp if k > 1 else pe[0].copy()) + vm * dt
            out.append(w * pp + (1 - w) * pe[k])
        else:
            p = p + w * vm * dt + (1 - w) * (pe[k] - pe[k - 1])
            out.append(p.copy())
    if P.get('gate'):   # nu gate: mean ensemble usable-feature count over frames [G0, G1) < NT -> fade in from G1 over F frames
        G0, G1, NT, F = P['gate']; nu = r['nu']
        if not (np.mean(nu[G0:G1]) < NT): return r['un'], False
        out = np.array(out); K = len(out)
        if K <= G1 + F: out = np.vstack([out, [out[-1] - pe[K - 1] + pe[j] for j in range(K, G1 + F + 1)]]); K = len(out)
        for j in range(K): out[j] = pe[j] + min(1.0, max(0.0, (j - G1) / F)) * (out[j] - pe[j])
    return rmse(r, np.array(out)), True

def run_retro(r, P):
    """At time T the estimator's velocity v_T (c0) is taken as the start velocity held fixed in the body (camera) frame:
    v(k) = R_k R_T^T v_T. Lag L = sum (v(k) - ve_k) dt over [T0, T]; offset c*L faded in over F s after T, then frozen."""
    r = prep(r); h = r['h']; Re = r['Re']; ve = r['ve']; pe = h[:, :3]
    if r['jit'] <= P.get('jit', 1.0): return r['un'], False
    KT = int(P.get('T', 4.0) * 20); KA = int(P.get('TA', 0.5) * 20)   # v_T averaged (in body frame) over the last TA s
    vb = np.mean([Re[k].T @ ve[k] for k in range(KT - KA + 1, KT + 1)], 0)
    L = np.zeros(3)
    for k in range(int(P.get('T0', 0) * 20) + 1, KT + 1):
        vk = Re[k] @ vb
        d = vk - ve[k]
        if P.get('pos'): d = d * (np.linalg.norm(vk) > np.linalg.norm(ve[k]))   # only under-speed frames
        L += d * r['dt'][k]
    if P.get('maxL'): n = np.linalg.norm(L); L = L * min(1, P['maxL'] / max(n, 1e-9))
    c = P.get('c', 1.0); F = int(P.get('F', 1.0) * 20)
    out = [pe[k] for k in range(KT + 1)] + [pe[k] + c * L * min(1, (k - KT) / max(F, 1)) for k in range(KT + 1, KT + F + 1)]
    return rmse(r, np.array(out)), True
