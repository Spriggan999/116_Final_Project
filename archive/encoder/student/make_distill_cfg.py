"""make_distill_cfg.py CH TEACHER_CKPT -> student/configs/student-S1-main-CH-distill-v2.yaml (same data/seed/steps/weights as CH-v2 + distillation)"""
import json, sys, copy
ch, t = sys.argv[1], sys.argv[2]
c = json.load(open(f'student/configs/student-S1-main-{ch}-v2.yaml'))
c['name'] = f'student-S1-{ch}-distill-v2'
c['loss']['w'].update(distill_out=1.0, distill_feat=0.5)
c['distill'] = {'teacher_ckpt': t, 'feat_levels': [1, 2, 3], 'outputs': ['depth_log', 'depth_logsig', 'flow', 'flow_logsig']}
c['sloss'] = {'si': 1.0, 'tc': 1.0}      # scale-invariant + temporal scale-consistency teacher depth (train_student.py)
c['experiment']['stage'] = 'distillation-v2'
c['experiment']['teacher'] = t
json.dump(c, open(f'student/configs/student-S1-main-{ch}-distill-v2.yaml', 'w'), indent=2)
print('ok', c['name'])
