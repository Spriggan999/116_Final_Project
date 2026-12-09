# s5 proxy generation helpers (private). Feeds: /dev/shm/proxy/feeds/<set>/<flight>; zstd backups: /tmp/proxy-94445/store (tmpfs, survives logout)
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
X=/var/tmp/realism-94445/proxy; FD=/dev/shm/proxy/feeds; ST=/tmp/proxy-94445/store
MF=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned/tools/make_feeds.py
mkdir -p $FD $ST $X/done
# one SET SCENE(.glb path or name) TIER YAW("" or "seg,spin") SEED [EXTRA]  -> one flight
one() {
  local set=$1 scene=$2 tier=$3 yaw=$4 seed=$5 extra=$6 stem; stem=$(basename $scene .glb)
  local mk=$X/done/$set--$stem; [ -f $mk ] && return 0; [ -f $mk.failed ] && return 0
  local job=$set-$stem; export GEN_OUT_ROOT=/dev/shm/proxy/eps/$job GEN_SPOOL=/dev/shm/proxy/spool/$job; mkdir -p $GEN_SPOOL
  rm -rf $GEN_OUT_ROOT/$set; local t0=$(date +%s)
  IG_YAW="$yaw" GEN_EXTRA="$extra" timeout -k 10 1200 $PY $X/tools/gen_s5.py $set $tier 2.5 $seed 1 $scene > $X/logs/gen_$job.log 2>&1
  local z=$(ls $GEN_OUT_ROOT/$set/*.zip 2>/dev/null | head -1)
  if [ -z "$z" ]; then echo "$(date +%T) FAIL $set $stem"; touch $mk.failed; rm -rf $GEN_OUT_ROOT $GEN_SPOOL; return 1; fi
  $PY $MF $FD/$set $z > /dev/null 2>&1
  for d in $FD/$set/sim-$stem-*; do
    local o=$ST/$set/$(basename $d); mkdir -p $o
    cp $d/config.json $d/frame_times.f64 $d/gt.f64 $d/imu.f64 $d/shape.txt $o/ && zstd -q -3 -T4 -f $d/frames.g8 -o $o/frames.g8.zst
    cp $GEN_OUT_ROOT/$set/generation.json $o/ 2>/dev/null
  done
  rm -rf $GEN_OUT_ROOT $GEN_SPOOL; touch $mk
  echo "$(date +%T) ok $set $stem $tier yaw=$yaw $(( $(date +%s) - t0 ))s"
}
