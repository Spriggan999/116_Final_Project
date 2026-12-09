"""student/train_student.py: run the SHARED trainer / evaluator (enc/train.py, enc/eval.py, enc/export.py) with a student model.

    python student/train_student.py train --config student/configs/student-S1.yaml [--max-minutes 45] [key=value ...]
    python student/train_student.py eval  --ckpt ckpt/student-S1-v1/best.pt --splits val,heldout [model.int_mode=...]

Nothing is forked: this only makes lib.model.build_model honour `model.builder` / `model.module` in the config (the hook requested
from encteacher in PROGRESS_encstudent.txt) and then calls the unchanged main() of the shared script.

Optional student-only loss terms (additive wrapper around lib.losses.compute_losses; active only if the config has `sloss` AND a
distillation teacher is loaded; configs without `sloss` behave exactly as before):
  sloss.si  weight of the scale-invariant teacher-depth term: per image, mean over pixels of |d - mean(d)| with d = ln depth_student -
            ln depth_teacher, on both frames of the pair (frame 2 from the student's swapped pass and a second teacher pass).
  sloss.tc  weight of the temporal scale-consistency term |mean(d_frame1) - mean(d_frame2)| (the student's ln-scale error must not
            change between consecutive frames: what an online scale state in the estimator needs).
  Pixels: teacher depth finite and below ln(max_depth); sky excluded on frame 1 where a semantic label exists. Works on unlabelled real pairs.
"""
import importlib
import os
import sys

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, E)

_TEACHER = {}


def _student_terms(batch, out, cfg, teacher_out, terms):
    import math
    import torch
    sl = cfg.get('sloss') or {}
    t = _TEACHER.get('model')
    if t is None or out.get('depth_log_2') is None or not (sl.get('si', 0) or sl.get('tc', 0)):
        return None
    with torch.no_grad():
        with torch.autocast('cuda', enabled=bool(cfg.train.get('amp', False)), dtype=torch.bfloat16):
            t1 = teacher_out['depth_log'] if teacher_out is not None else t(batch['img1'], batch['img2'], batch['K'])['depth_log']
            t2 = t(batch['img2'], batch['img1'], batch['K'])['depth_log']
    t1, t2 = t1.float(), t2.float()
    lim = math.log(float(cfg.data.get('max_depth', 200.0)))
    m1 = torch.isfinite(t1) & (t1 < lim)
    m2 = torch.isfinite(t2) & (t2 < lim)
    if 'sem' in batch and cfg.data.get('sky_id', -1) >= 0:
        m1 = m1 & ~((batch['sem'] == cfg.data.sky_id).unsqueeze(1) & batch['avail']['sem'].view(-1, 1, 1, 1))

    def bias_dev(s, tt, m):
        m = m.float(); n = m.sum((1, 2, 3)).clamp(min=1.0)
        b = ((s.float() - tt) * m).sum((1, 2, 3)) / n
        dev = ((s.float() - tt - b.view(-1, 1, 1, 1)).abs() * m).sum((1, 2, 3)) / n
        return b, dev, n
    b1, dv1, n1 = bias_dev(out['depth_log'], torch.nan_to_num(t1), m1)
    b2, dv2, n2 = bias_dev(out['depth_log_2'], torch.nan_to_num(t2), m2)
    ok = (n1 > 100) & (n2 > 100)
    if not bool(ok.any()):
        return None
    l_si = 0.5 * (dv1[ok].mean() + dv2[ok].mean())
    l_tc = (b1 - b2)[ok].abs().mean()
    terms['s_depth_si'], terms['s_depth_tc'] = l_si.detach(), l_tc.detach()
    terms['s_depth_bias_abs'] = b1[ok].abs().mean().detach()
    return float(sl.get('si', 0)) * l_si + float(sl.get('tc', 0)) * l_tc


def install():
    import lib  # noqa: F401  (numpy 2.3 first)
    import lib.model as LM
    import lib.losses as LL
    if getattr(LM.build_model, '_student_hook', False):
        return
    orig = LM.build_model

    def build_model(cfg):
        b = cfg.model.get('builder')
        if b:
            return getattr(importlib.import_module(cfg.model.module), b)(cfg)
        return orig(cfg)
    build_model._student_hook = True
    LM.build_model = build_model

    orig_cl = LL.compute_losses

    def compute_losses(batch, out, cfg, crit=None, teacher_out=None):
        total, terms = orig_cl(batch, out, cfg, crit, teacher_out=teacher_out)
        if cfg.get('sloss') and _TEACHER.get('model') is not None and out['depth_log'].requires_grad:
            extra = _student_terms(batch, out, cfg, teacher_out, terms)
            if extra is not None:
                total = total + extra
        return total, terms
    LL.compute_losses = compute_losses


def patch_train(mod):
    """keep a handle on the frozen teacher that train.main() loads"""
    orig = mod.load_teacher

    def load_teacher(cfg, device):
        t, ch = orig(cfg, device)
        _TEACHER['model'] = t
        return t, ch
    mod.load_teacher = load_teacher


if __name__ == '__main__':
    tool = sys.argv[1]
    assert tool in ('train', 'eval', 'export')
    sys.argv = [os.path.join(E, tool + '.py')] + sys.argv[2:]
    install()
    mod = importlib.import_module(tool)
    if tool == 'train':
        patch_train(mod)
    mod.main()
