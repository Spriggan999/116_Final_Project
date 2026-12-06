# vins_mid: medium-fuel vins (unfinished)

Copy of `../vins_fast` (solution.cpp, vmap.inc, weights, hostsimd/, build scripts, mini/) plus the ensemble scripts of
`../vins_hi` (make_ens.py, build_ens.sh, build_list.sh). Aim: a build between vins_mini (~0.47 M per frame) and vins_fast (~1.6 M).

Changes from vins_fast: `ENS_MEMBER` / `ENS_NO_MEM` flags in solution.cpp and mini/solution.cpp (as in vins_hi; without them
nothing changes: the default builds are code-identical). `make_ens.py` member specs may start with `mini:` (vins_mini base flags,
mini/solution.cpp) or `fast:` (default, x155 base flags). Host binaries are named `host_vmid_*` / `host_vmidm_*`.

First host results (156 development flights, mean unaligned ATE; fuel not measured): vins_fast_s3_lf flags 0.614;
same + `-DPIPE_CAP=1.1e6 -DPIPE_MAX=5` 0.607; + `-DPIPE_CAP=0.9e6 -DPIPE_MAX=6` 0.660; vins_mini_s3_lf 1.051.
Work stopped before any fuel measurement or test-set run.
