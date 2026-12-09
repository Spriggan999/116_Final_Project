#!/usr/bin/env bash
# CPU colour ablation in the flow+depth diagnostic (equal measured fuel, S1 level), 2 at a time.
R=/var/tmp/realism-94445/enc/student/diag/run.sh
( bash $R c_g --student S1 --chans g --nblk 4 --steps 4000 --threads 3 ; bash $R c_mix1 --student S1 --chans mix1 --nblk 4 --steps 4000 --threads 3 ) &
( bash $R c_rgb --student S1 --chans rgb --nblk 2 --steps 4000 --threads 3 ; bash $R c_mix2 --student S1 --chans mix2 --nblk 3 --steps 4000 --threads 3 ) &
wait
