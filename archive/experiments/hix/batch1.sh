#!/usr/bin/env bash
cd /var/tmp/realism-94445/hix
run() { [ -s res/$1.txt ] && grep -q ALL res/$1.txt && return; echo "$(date +%H:%M) $1 $(./ev.sh "$1" "$2")" >> batch.log; }
run vpweak "-DVP_MIN=1.6 -DVP_K=2.4"
run vpstrong "-DVP_MIN=0.4 -DVP_K=0.6"
run nozv "-DZV_PX=0.0"
run dpf3 "-DDPF_SIG=3.0"
run dpf14 "-DDPF_SIG=1.4"
run vpoff "-DVPRIOR_SIG=0.0"
