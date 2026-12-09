#!/usr/bin/env bash
# UZH-FPV snapdragon (with GT): fetch left PNGs + txt (3 range connections) -> convert_uzhfpv.py -> feeds/all -> delete raw.
# Resumable: feeds/all/.done_uzh_<seq>. Run: setsid nohup bash pipe_uzh.sh [seqs] >> ../logs/uzh.log 2>&1 < /dev/null &
R=/var/tmp/realism-94445/real2; T=$R/tools
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
B=https://download.ifi.uzh.ch/rpg/web/datasets/uzh-fpv-newer-versions/v3
SEQS=${@:-indoor_forward_3 indoor_forward_5 indoor_forward_6 indoor_forward_7 indoor_forward_9 indoor_forward_10 outdoor_forward_1 outdoor_forward_3 outdoor_forward_5 outdoor_45_1}
for s in $SEQS; do
  [ -f $R/feeds/all/.done_uzh_$s ] && continue
  avail=$(df --output=avail -k / | tail -1)
  if [ $avail -lt 1500000 ]; then echo "$(date) low disk ($avail kB), stopping before $s"; exit 1; fi
  echo "=== $(date) $s  free $((avail/1024)) MB"
  c=${s%_*}; C=$R/dl/calib/$c/${c}_calib_snapdragon
  D=$R/dl/uzh/$s
  [ -f $D/.complete ] || $PY -I $T/uzh_fetch.py $B/${s}_snapdragon_with_gt.zip $D 2>&1 | grep -v "^[0-9]*/" || true
  [ -f $D/.complete ] || { echo "fetch failed $s"; continue; }
  $PY -I $T/convert_uzhfpv.py $D $C/camchain-imucam-..${c}_calib_snapdragon_imu.yaml $C/imu.yaml $R/dl/x --prefix uzh 2>&1 | grep -v -i warning
  ls $R/feeds/all | grep -q "uzh-$s-" && { touch $R/feeds/all/.done_uzh_$s; rm -rf $D; }
done
echo "=== UZH DONE $(date)"
