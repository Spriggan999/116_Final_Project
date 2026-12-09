#!/usr/bin/env bash
cd /var/tmp/realism-94445/enc/downstream; source ../tools/env.sh
R() { tag=$1; bin=$2; shift 2; env "$@" $PY tools/evalenc.py run bin/host_venc_$bin --side oracle/side_gt --tag $tag --workers 14 > /dev/null; }
R gt_dpf_s10 dpf_s10; R gt_dpf_s20.clean dpf_s20; R gt_dpf_s30 dpf_s30; R gt_dpf_het dpf_het; R gt_dpf_s100 dpf_s100; R gt_med med
for b in sc_s20 sc_s30; do
  R gt_$b.clean $b; R gt_$b.f3 $b ENC_PERT_FBIAS=0.3; R gt_$b.f5 $b ENC_PERT_FBIAS=0.5
  R gt_$b.f3i2 $b ENC_PERT_FBIAS=0.3 ENC_PERT_IBIAS=0.2; R gt_$b.f5i5 $b ENC_PERT_FBIAS=0.5 ENC_PERT_IBIAS=0.5
  R gt_$b.f3i3n3 $b ENC_PERT_FBIAS=0.3 ENC_PERT_IBIAS=0.3 ENC_PERT_NOISE=0.3
done
# accuracy bar for the fixed-scale prior: per-flight bias sd (fb), per-frame bias (i), per-cell noise (n)
for b in dpf_s10 dpf_s20; do
  for fb in 0.05 0.1 0.15 0.2 0.3; do R gt_$b.f$fb $b ENC_PERT_FBIAS=$fb; R gt_$b.f${fb}i1n2 $b ENC_PERT_FBIAS=$fb ENC_PERT_IBIAS=0.1 ENC_PERT_NOISE=0.2; done
  for c in -0.2 -0.1 0.1 0.2; do R gt_$b.b$c $b ENC_PERT_BIAS=$c; done
  R gt_$b.i2 $b ENC_PERT_IBIAS=0.2; R gt_$b.n3 $b ENC_PERT_NOISE=0.3
done
echo MATRIX_DONE
