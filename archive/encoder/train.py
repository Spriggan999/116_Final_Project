"""Config-driven multi-task trainer (teacher and student). Owner: encteacher.

    flock gpu.lock python train.py --config configs/teacher-s.yaml [--max-minutes 45] [--fresh] [key=value ...]

Resumes automatically from ckpt/<name>/last.pt (model, EMA, criterion, optimizer, scaler, step, RNG, W&B run id).
A turn ends cleanly (checkpoint written) after --max-minutes if another job is waiting for the GPU lock, or after
--hard-minutes regardless. Exit code 0 = finished all steps, 3 = turn ended, more to do.
"""
import argparse, copy, json, math, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.environ.setdefault('WANDB_DIR', os.path.join(ROOT, 'wandb'))
os.environ.setdefault('WANDB_CACHE_DIR', os.path.join(ROOT, 'wandb', 'cache'))
os.environ.setdefault('WANDB_DATA_DIR', os.path.join(ROOT, 'wandb', 'data'))
os.environ.setdefault('WANDB_CONFIG_DIR', os.path.join(ROOT, 'wandb', 'config'))
for k in ('TORCH_HOME', 'XDG_CACHE_HOME'):
    os.environ.setdefault(k, os.path.join(ROOT, 'cache'))

import lib  # noqa: F401  (safe numpy first)
import numpy as np
import torch
import torch.nn.functional as F
from lib.config import load_config, to_plain, to_ad
from lib.model import build_model, count_params
from lib.losses import MultiTaskLoss, compute_losses, KENDALL
from lib.data_iface import make_loader, prepare
from lib.adapter import finalize_cfg
from eval import evaluate, amp_ctx, load_model

LOCK = os.path.join(ROOT, 'gpu.lock')


def lock_contended():
    """True if another `flock ... gpu.lock` process (not one of my ancestors) exists, i.e. someone is waiting."""
    anc, pid = set(), os.getpid()
    while pid > 1:
        anc.add(pid)
        try:
            with open(f'/proc/{pid}/stat') as f:
                pid = int(f.read().rsplit(')', 1)[1].split()[1])
        except Exception:
            break
    try:
        pids = subprocess.run(['pgrep', '-x', 'flock'], capture_output=True, text=True).stdout.split()
    except Exception:
        return False
    for p in pids:
        try:
            with open(f'/proc/{p}/cmdline', 'rb') as f:
                cmd = f.read().decode(errors='ignore')
        except Exception:
            continue
        if 'gpu.lock' in cmd and int(p) not in anc:
            return True
    return False


def lr_at(step, t):
    if step < t.warmup:
        return t.lr * (step + 1) / t.warmup
    p = min(1.0, (step - t.warmup) / max(1, t.total_steps - t.warmup))
    return t.min_lr + 0.5 * (t.lr - t.min_lr) * (1 + math.cos(math.pi * p))


def param_groups(model, crit, wd):
    decay, no_decay = [], []
    for n, p in list(model.named_parameters()) + list(crit.named_parameters()):
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or n.endswith('.gamma') or 'logvar' in n else decay).append(p)
    return [{'params': decay, 'weight_decay': wd}, {'params': no_decay, 'weight_decay': 0.0}]


def save_ckpt(path, **kw):
    tmp = path + '.tmp'
    torch.save(kw, tmp)
    os.replace(tmp, path)


def wandb_online():
    """login test by exit code only (never reads or prints key files)"""
    if os.environ.get('WANDB_MODE'):
        return os.environ['WANDB_MODE'] != 'offline'
    try:
        r = subprocess.run([sys.executable, '-c', 'import wandb; wandb.Api(timeout=20).viewer'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
        return r.returncode == 0
    except Exception:
        return False


def load_teacher(cfg, device):
    """frozen teacher for distillation (students): returns (model, channels) or (None, None)"""
    p = cfg.distill.get('teacher_ckpt')
    if not p:
        return None, None
    t, _, _ = load_model(p, device)
    for q in t.parameters():
        q.requires_grad_(False)
    return t, t.channels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--max-minutes', type=float, default=45.0)
    ap.add_argument('--hard-minutes', type=float, default=600.0)
    ap.add_argument('--fresh', action='store_true')
    ap.add_argument('--no-wandb', action='store_true')
    ap.add_argument('overrides', nargs='*')
    a = ap.parse_args()
    cfg = finalize_cfg(load_config(a.config, a.overrides))
    T = cfg.train
    dev = 'cuda'
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out_dir = os.path.join(ROOT, 'ckpt', cfg.name)
    os.makedirs(out_dir, exist_ok=True)
    last = os.path.join(out_dir, 'last.pt')

    torch.manual_seed(cfg.seed)
    model = build_model(cfg).to(dev)
    if T.channels_last:
        model = model.to(memory_format=torch.channels_last)
    teacher, t_ch = load_teacher(cfg, dev)
    crit = MultiTaskLoss(cfg, model.channels if teacher is not None else None, t_ch).to(dev)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(param_groups(model, crit, T.wd), lr=T.lr, betas=(0.9, 0.999))
    use_scaler = T.amp and T.amp_dtype == 'fp16'
    scaler = torch.amp.GradScaler('cuda', init_scale=256.0, enabled=use_scaler)
    step, best, run_id, seen = 0, float('inf'), None, {}
    if os.path.exists(last) and not a.fresh:
        ck = torch.load(last, map_location='cpu', weights_only=True)
        model.load_state_dict(ck['model']); ema.load_state_dict(ck['ema']); crit.load_state_dict(ck['crit'])
        opt.load_state_dict(ck['opt']); scaler.load_state_dict(ck['scaler'])
        step, best, run_id, seen = ck['step'], ck['best'], ck.get('wandb_id'), ck.get('seen', {})
        torch.set_rng_state(ck['rng_cpu']); torch.cuda.set_rng_state(ck['rng_cuda'])
        print(f'[resume] {last} step {step} best {best:.4f} wandb {run_id}', flush=True)
    elif cfg.train.get('init_ckpt'):      # v3: fine-tune -- weights (EMA) + task weights from a checkpoint; fresh optimiser and schedule
        ck = torch.load(cfg.train.init_ckpt, map_location='cpu', weights_only=True)
        sd = ck['ema'] if ck.get('ema') is not None else ck['model']
        model.load_state_dict(sd); ema.load_state_dict(sd)
        try:
            crit.load_state_dict(ck['crit'])
        except Exception as ex:
            print(f'[init] crit state not loaded ({ex})', flush=True)
        print(f"[init] weights from {cfg.train.init_ckpt} (step {ck.get('step')})", flush=True)
    n_par = count_params(model)
    print(f'[model] {cfg.name} params {n_par}', flush=True)

    run = None
    if not a.no_wandb:
        import wandb
        online = wandb_online()
        run = wandb.init(project='vio-encoder', group=cfg.group, name=cfg.name, id=run_id, resume='allow',
                         mode='online' if online else 'offline', config=to_plain(cfg), dir=os.environ['WANDB_DIR'])
        run_id = run.id
        run.summary['params_total'], run.summary['params_encoder'] = n_par['total'], n_par['encoder']
        print(f'[wandb] id {run_id} mode {"online" if online else "offline"} dir {run.dir}', flush=True)

    def checkpoint(path):
        save_ckpt(path, model=model.state_dict(), ema=ema.state_dict(), crit=crit.state_dict(), opt=opt.state_dict(),
                  scaler=scaler.state_dict(), step=step, best=best, wandb_id=run_id, cfg=to_plain(cfg), seen=seen,
                  rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state(), params=n_par)

    def validate():
        nonlocal best
        t0 = time.time()
        res, panels = evaluate(ema, cfg.data.val_split, cfg, max_batches=T.val_batches, n_panels=T.panel_n, crit=crit)
        score = res.get('rgb/all/score', float('inf'))
        log = {('val_' + k): v for k, v in res.items() if isinstance(v, (int, float)) and math.isfinite(v)}
        hb = T.get('heldout_batches', 0)
        if hb and not cfg.data.overfit_n:      # held-out sources (never trained on)
            try:
                r3, _ = evaluate(ema, 'heldout', cfg, max_batches=hb, colours=('rgb',))
                log.update({('heldout_' + k): v for k, v in r3.items() if isinstance(v, (int, float)) and math.isfinite(v)})
                res.update({('heldout:' + k): v for k, v in r3.items()})
            except ValueError as e:
                print(f'[val] no held-out split: {e}', flush=True)
        if cfg.data.overfit_n:      # overfit test: also evaluate on the training subset itself
            r2, panels = evaluate(ema, make_loader(cfg, cfg.data.train_split, True, dev, n_batches=max(1, cfg.data.overfit_n // cfg.data.batch_size)),
                                  cfg, colours=('rgb',), n_panels=T.panel_n, crit=crit)
            log.update({('trainset_' + k): v for k, v in r2.items() if isinstance(v, (int, float)) and math.isfinite(v)})
        if run is not None:
            import wandb
            log['val_panels'] = [wandb.Image(p, caption=f'step {step} sample {i}') for i, p in enumerate(panels)]
            for task in ('flow', 'depth'):
                rows = res.get(f'rgb/calib/{task}_bins')
                if rows:
                    log[f'val_calib_{task}'] = wandb.Table(columns=['sigma_lo', 'sigma_hi', 'count', 'mean_sigma', 'mean_error'], data=rows)
            run.log(log, step=step)
        with open(os.path.join(out_dir, 'val_log.jsonl'), 'a') as f:
            f.write(json.dumps({'step': step, **{k: v for k, v in res.items() if isinstance(v, (int, float))}}) + '\n')
        if panels:
            import cv2
            cv2.imwrite(os.path.join(out_dir, 'panel_latest.jpg'), panels[0][..., ::-1])
        keys = ['rgb/all/flow_epe_valid', 'grey/all/flow_epe_valid', 'rgb/all/depth_absrel_metric', 'rgb/all/depth_absrel_rel', 'rgb/all/normal_mean_deg',
                'rgb/all/sem_miou', 'rgb/all/status_acc', 'rgb/all/pose_rot_deg', 'rgb/all/pose_dir_deg', 'rgb/all/inst_group_iou',
                'rgb/all/depth_bias_abs', 'rgb/all/depth_tc_abs', 'heldout:rgb/all/depth_bias_abs', 'rgb/collapse/f32_pooled_erank', 'rgb/all/score']
        print(f'[val] step {step} ' + ' '.join(f'{k.split("/", 1)[1] if k.startswith("rgb") else k}={res.get(k, float("nan")):.3f}' for k in keys)
              + f' ({time.time() - t0:.0f}s)', flush=True)
        if score < best:
            best = score
            checkpoint(os.path.join(out_dir, 'best.pt'))
        return res

    loader = make_loader(cfg, cfg.data.train_split, train=True, device=dev, seed=cfg.seed * 1000 + step)
    it = iter(loader)
    t_start = t_ck = time.time()
    t_log, n_log = time.time(), 0
    acc = {}
    doms = list(cfg.data.domains)
    stop, user_stop = False, False
    model.train(); crit.train()
    gen = torch.Generator(device=dev).manual_seed(cfg.seed * 7919 + step)
    while step < T.total_steps and not stop:
        try:
            raw = next(it)
        except StopIteration:
            it = iter(loader)
            raw = next(it)
        b = prepare(raw, cfg, dev, train=True, gen=gen)
        lr = lr_at(step, T)
        for g in opt.param_groups:
            g['lr'] = lr
        with amp_ctx(cfg):
            img1, img2 = b['img1'], b['img2']
            if T.channels_last:
                img1, img2 = img1.contiguous(memory_format=torch.channels_last), img2.contiguous(memory_format=torch.channels_last)
            out = model(img1, img2, b['K'])
            t_out = None
            if teacher is not None:
                with torch.no_grad():
                    t_out = teacher(img1, img2, b['K'])
        total, terms = compute_losses(b, out, cfg, crit, teacher_out=t_out)
        if not torch.isfinite(total):
            print(f'[warn] non-finite loss at step {step}: ' + str({k: float(v) for k, v in terms.items() if not math.isfinite(float(v))}), flush=True)
            opt.zero_grad(set_to_none=True)
            step += 1
            continue
        scaler.scale(total / T.accum).backward()
        if (step + 1) % T.accum == 0:
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(crit.parameters()), T.clip)
            scaler.step(opt); scaler.update()
            opt.zero_grad(set_to_none=True)
            terms['grad_norm'] = gn.detach()
            d = min(T.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm.detach(), 1 - d)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
        step += 1
        n_log += b['img1'].shape[0]
        for k, v in terms.items():
            v = float(v)
            if math.isfinite(v):
                s = acc.setdefault(k, [0.0, 0])
                s[0] += v; s[1] += 1
        for i in b['domain'].tolist():
            nm = doms[i] if i < len(doms) else f'domain{i}'
            seen[nm] = seen.get(nm, 0) + 1

        if step % T.log_every == 0:
            dt = time.time() - t_log
            log = {('train/' + k): s[0] / s[1] for k, s in acc.items()}
            log.update({'lr': lr, 'samples_per_s': n_log / dt, 'gpu_mem_gb': torch.cuda.max_memory_allocated() / 1e9,
                        'pairs_seen': step * cfg.data.batch_size})
            log.update({f'data/seen_{k}': v for k, v in seen.items()})
            sf = (crit.sem_freq / crit.sem_freq.sum()).tolist()
            log.update({f'data/sem_freq_{i:02d}': v for i, v in enumerate(sf)})
            log.update({f'data/status_freq_{i}': v for i, v in enumerate((crit.status_freq / crit.status_freq.sum()).tolist())})
            if run is not None:
                run.log(log, step=step)
            g = lambda k: log.get('train/' + k, float('nan'))
            print(f'[{step}/{T.total_steps}] loss {g("total"):.3f} epe {g("flow_epe"):.2f} dmet {g("depth_metric_l1"):.3f} drel {g("depth_rel"):.3f} '
                  f'nrm {g("normals"):.3f} sem {g("sem"):.3f} st {g("status"):.3f} rot {g("pose_rot_deg"):.2f} dir {g("pose_dir_chord"):.2f} '
                  f'nce {g("nce"):.2f} acc {g("nce_acc"):.2f} | lr {lr:.2e} {n_log / dt:.0f} pairs/s mem {log["gpu_mem_gb"]:.1f}G', flush=True)
            acc, t_log, n_log = {}, time.time(), 0

        if step % T.val_every == 0 or step == T.total_steps:
            validate()
            checkpoint(last); t_ck = time.time()
            model.train(); crit.train()
        elif time.time() - t_ck > T.ckpt_minutes * 60:
            checkpoint(last); t_ck = time.time()
        el = (time.time() - t_start) / 60
        if step % 20 == 0 and (el > a.hard_minutes or (el > a.max_minutes and lock_contended())):
            print(f'[turn] ending after {el:.1f} min at step {step} (lock contended or hard limit)', flush=True)
            stop = True
        if step % 20 == 0 and os.path.exists(os.path.join(out_dir, 'STOP')):      # graceful stop: touch ckpt/<name>/STOP
            os.remove(os.path.join(out_dir, 'STOP'))
            print(f'[turn] STOP file found at step {step}: checkpoint and exit (exit code 4, no auto-restart)', flush=True)
            stop, user_stop = True, True
    checkpoint(last)
    if run is not None:
        run.finish()
    print(f'[done] step {step}/{T.total_steps} best {best:.4f}', flush=True)
    sys.exit(0 if step >= T.total_steps else (4 if user_stop else 3))


if __name__ == '__main__':
    main()
