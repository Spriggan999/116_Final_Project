#!/usr/bin/env bash
# G1 checks: viobench check, 6-episode sandbox, host==wasm on fz-room and EuRoC MH01-01
P=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; X=/var/tmp/realism-94445/proxy
cd /dev/shm/proxy && $(dirname $P)/viobench check $X/src/g1.wasm > $X/logs/g1_check.txt 2>&1
bash $X/tools/sbv.sh g1 dk_ref_unused 2>/dev/null
cd /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/msckf
$P $X/tools/wrun.py $X/src/g1.wasm /var/tmp/realism-94445/real/eps/euroc-mh/euroc-MH_01_easy-01.zip /dev/shm/proxy/wv/g1_emh > $X/logs/g1_wemh.txt 2>&1
$P $X/tools/wrun.py $X/src/g1.wasm /var/tmp/realism-94445/fuelzips/zips/fz-room-sim-ProcTHOR-Train-170-0000.zip /dev/shm/proxy/wv/g1_room > $X/logs/g1_wroom.txt 2>&1
echo SBG DONE
