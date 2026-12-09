#!/usr/bin/env bash
# scale-state oracle matrix (resumable: evalenc caches per flight). bash tools/run_scale_matrix.sh
cd /var/tmp/realism-94445/enc/downstream; source ../tools/env.sh
R() { tag=$1; bin=$2; shift 2; env "$@" $PY tools/evalenc.py run bin/host_venc_$bin --side oracle/side_gt --tag $tag --workers 14 > /dev/null; }
$PY tools/evalenc.py run bin/host_venc_ref_chk --tag ref_chk --workers 14 >/dev/null
R gt_dpf_s20_chk dpf_s20
for b in dpf_s20 sc_s20 sc_s30; do
  R gt_$b.clean $b
  R gt_$b.f3 $b ENC_PERT_FBIAS=0.3
  R gt_$b.f5 $b ENC_PERT_FBIAS=0.5
  R gt_$b.f3i2 $b ENC_PERT_FBIAS=0.3 ENC_PERT_IBIAS=0.2
  R gt_$b.f5i5 $b ENC_PERT_FBIAS=0.5 ENC_PERT_IBIAS=0.5
  R gt_$b.f3i3n3 $b ENC_PERT_FBIAS=0.3 ENC_PERT_IBIAS=0.3 ENC_PERT_NOISE=0.3
done
$PY tools/evalenc.py cmp ref ref_chk gt_dpf_s20_chk gt_dpf_s20
for c in clean f3 f5 f3i2 f5i5 f3i3n3; do $PY tools/evalenc.py cmp ref gt_dpf_s20.$c gt_sc_s20.$c gt_sc_s30.$c | tail -3; done
