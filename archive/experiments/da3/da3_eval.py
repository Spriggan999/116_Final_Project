"""Chain DA3 chunk outputs into one trajectory and score DA3 and vins_fast_s3 on exactly the same (subsampled) frames
with viobench's own metrics (evaluate_trajectory: unaligned ATE in c0, Sim(3) ATE, Sim(3) scale).
    python da3_eval.py TAG EP.zip ... [--json OUT.json]"""
import argparse, json
from pathlib import Path
import numpy as np
from viobench.tools.datasets.storage import read_episode
from viobench.tools.geometry import invert, matrices_to_poses
from viobench.tools.runner.metrics import evaluate_trajectory, umeyama_sim3

DA3 = Path('/var/tmp/realism-94445/da3/out'); VINS = Path('/var/tmp/realism-94445/da3/vins')


def rot_mean(Rs):
    U, _, Vt = np.linalg.svd(sum(Rs))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ S @ Vt


def chain(d, mode):
    """Chain chunks into one trajectory. Each chunk (raw DA3 units, its own arbitrary scale) is mapped onto the chain by
    a rotation (chordal mean over the overlap frames), a scale and a translation (overlap camera centres):
      mode 'depth': scale = median ratio of the two chunks' depth maps of the same overlap frames (robust, DA3-streaming
                    style; no camera motion needed in the overlap);
      mode 'sim3':  scale fitted on the overlap camera centres (needs motion in the overlap).
    Metric units: each chunk's DA3METRIC factor (metres per raw unit, least squares on confident pixels, known focal)
    converted to chain units; the median over chunks is applied to the whole trajectory."""
    w2c, chunks, sk = d['w2c'], d['chunks'], d['scale_known']
    n = int(chunks[-1][1]); g = np.full((n, 4, 4), np.nan)
    offs = np.concatenate([[0], np.cumsum([e - s for s, e in chunks])])
    r = np.ones(len(chunks))
    for c, (s, e) in enumerate(chunks):
        T = np.linalg.inv(w2c[offs[c]:offs[c + 1]])
        if c == 0:
            g[s:e] = T; continue
        ps, pe = chunks[c - 1]; ov = np.arange(s, pe); loc = ov - s
        R = rot_mean([g[k, :3, :3] @ T[j, :3, :3].T for k, j in zip(ov, loc)])
        A, B = g[ov, :3, 3], T[loc, :3, 3]
        if mode == 'depth':
            dp = d['dsmall'][offs[c - 1] + ov - ps].astype(float); dc = d['dsmall'][offs[c] + loc].astype(float)
            cp = d['csmall'][offs[c - 1] + ov - ps].astype(float); cc = d['csmall'][offs[c] + loc].astype(float)
            m = (cp >= np.median(cp)) & (cc >= np.median(cc)) & (dp > 1e-3) & (dc > 1e-3)
            sc = r[c - 1] * float(np.median(dp[m] / dc[m]))
        else:
            Bc = (R @ (B - B.mean(0)).T).T; Ac = A - A.mean(0)
            sc = float((Ac * Bc).sum() / max((Bc ** 2).sum(), 1e-12))
        r[c] = sc
        t = A.mean(0) - sc * R @ B.mean(0)
        new = T.copy(); new[:, :3, :3] = R @ T[:, :3, :3]; new[:, :3, 3] = (sc * (R @ T[:, :3, 3].T)).T + t
        g[pe:e] = new[pe - s:]
    metres = float(np.median(sk / r))
    g[:, :3, 3] *= metres
    rel = invert(g[0]) @ g
    return np.concatenate([matrices_to_poses(rel), np.zeros((n, 6))], 1), r


def chain_anchor(d):
    """Anchor chaining: every chunk also saw the same A anchor frames spread over the whole flight; each chunk is mapped
    onto chunk 0 by a Sim(3) fitted on the anchor camera centres (Umeyama) with the rotation from the anchor
    orientations. Metric scale = median over chunks of the DA3METRIC factor converted to chunk-0 units."""
    w2c, chunks, sk, anc = d['w2c'], d['chunks'], d['scale_known'], d['anchors']
    A = len(anc); n = int(chunks[-1][1]); g = np.full((n, 4, 4), np.nan); off = 0; ref = None; r = np.ones(len(chunks))
    for c, (s, e) in enumerate(chunks):
        T = np.linalg.inv(w2c[off:off + e - s + A]); off += e - s + A
        Ta = T[e - s:]
        if ref is None:
            ref = Ta; g[s:e] = T[:e - s]; continue
        sc, _, _ = umeyama_sim3(Ta[:, :3, 3], ref[:, :3, 3])
        R = rot_mean([ref[k, :3, :3] @ Ta[k, :3, :3].T for k in range(A)])
        t = ref[:, :3, 3].mean(0) - sc * R @ Ta[:, :3, 3].mean(0)
        new = T[:e - s].copy(); new[:, :3, :3] = R @ new[:, :3, :3]; new[:, :3, 3] = (sc * (R @ T[:e - s, :3, 3].T)).T + t
        g[s:e] = new; r[c] = sc
    g[:, :3, 3] *= float(np.median(sk / r))
    rel = invert(g[0]) @ g
    return np.concatenate([matrices_to_poses(rel), np.zeros((n, 6))], 1), r


def windowed(d, gt, vest):
    """Local accuracy: Sim(3) ATE of each chunk's own DA3 poses (no chaining) and of vins_fast on the same window of
    frames (9-12 s); windows where the camera moves < 1 m are skipped (Sim(3) of a hover window is meaningless)."""
    out_d, out_v = [], []; off = 0; A = len(d['anchors']) if 'anchors' in d else 0
    for s, e in d['chunks']:
        T = np.linalg.inv(d['w2c'][off:off + e - s]); off += e - s + A
        if np.linalg.norm(np.diff(gt[s:e, :3], axis=0), axis=1).sum() < 1.0:
            continue
        for est, out in ((T[:, :3, 3], out_d), (vest[s:e, :3], out_v)):
            sc, R, t = umeyama_sim3(est, gt[s:e, :3])
            out.append(np.sqrt(np.mean(np.sum(((sc * (R @ est.T)).T + t - gt[s:e, :3]) ** 2, 1))))
    return float(np.mean(out_d)), float(np.mean(out_v)), len(out_d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tag'); ap.add_argument('episodes', nargs='+'); ap.add_argument('--json')
    a = ap.parse_args()
    rows = []
    keys = ['sim3_ate_rmse', 'ate_rmse', 'sim3_scale', 'rotation_rmse', 'rpe_translation_rmse']
    for path in a.episodes:
        k = Path(path).stem; f = DA3 / f'{k}__{a.tag}.npz'
        if not f.exists():
            continue
        d = np.load(f); ep = read_episode(path, frames='none')
        idx = d['idx']; gt = ep.ground_truth_state()[idx]; t = ep.frame_times[idx]
        v = np.load(VINS / f'{k}.npz')
        r = dict(ep=k, frames=len(idx), gpu_s=float(d['gpu_s'].sum()), peak_gb=float(d['peak_gpu_gb']),
                 vins_full=json.loads((VINS / f'{k}.json').read_text())['metrics']['ate_rmse'])
        da3 = [('da3', chain_anchor(d)[0])] if 'anchors' in d and len(d['anchors']) else [('da3', chain(d, 'depth')[0]), ('da3m', chain(d, 'sim3')[0])]
        for name, est in da3 + [ ('vins', v['est'][idx])]:
            m = evaluate_trajectory(gt, est, t).as_dict()
            r.update({f'{name}_{q}': m[q] for q in keys})
        r['win_da3'], r['win_vins'], r['win_n'] = windowed(d, gt, v['est'][idx])
        rows.append(r)
        print(f"{k:30s} DA3 sim3 {r['da3_sim3_ate_rmse']:.3f} ate {r['da3_ate_rmse']:.3f} s {r['da3_sim3_scale']:.2f} rot {np.degrees(r['da3_rotation_rmse']):.1f}d | "
              + (f"DA3ov sim3 {r['da3m_sim3_ate_rmse']:.3f} ate {r['da3m_ate_rmse']:.3f} s {r['da3m_sim3_scale']:.2f} | " if 'da3m_ate_rmse' in r else '') +
              f"vins sim3 {r['vins_sim3_ate_rmse']:.3f} ate {r['vins_ate_rmse']:.3f} s {r['vins_sim3_scale']:.2f} rot {np.degrees(r['vins_rotation_rmse']):.1f}d | window sim3 DA3 {r['win_da3']:.3f} vins {r['win_vins']:.3f} (n {r['win_n']})")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
