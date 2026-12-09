#!/usr/bin/env bash
# Converts every MidAir trajectory whose four frame zips are complete (zip directory readable) and whose condition has
# sensor_records.zip; verifies the result (verify_derived.py); deletes the raw zips of that trajectory only when the checks pass.
# Loops until the downloader has printed ALL_DONE and nothing is left to convert. Never touches incomplete files.
cd /var/tmp/realism-94445/enc; source tools/env.sh
RAW=data/raw_midair/MidAir; OUT=data/shards/main/midair; mkdir -p $OUT data/queue/done
zipok() { $PY -c "import zipfile, sys; z = zipfile.ZipFile(sys.argv[1]); sys.exit(0 if len(z.namelist()) > 100 else 1)" "$1" 2>/dev/null; }
while true; do
  left=0
  for cd in $RAW/*/*/; do
    cd=${cd%/}; [ -f $cd/sensor_records.zip ] || continue
    for td in $cd/color_left/trajectory_*/; do
      t=$(basename $td); id=midair-$(basename $(dirname $cd))-$(basename $cd)-$t
      [ -f data/queue/done/$id ] && continue
      left=1; ok=1
      for m in color_left depth normals segmentation; do zipok $cd/$m/$t/frames.zip || ok=0; done
      [ $ok = 1 ] || continue
      rm -f $OUT/midair-midair-$(basename $(dirname $cd))-$(basename $cd)-${t#trajectory_}-*.zip
      $PY tools/conv_midair.py $cd $t $OUT --period 13 || { echo "CONVERT FAILED $id"; continue; }
      $PY tools/verify_derived.py "$OUT/midair-midair-$(basename $(dirname $cd))-$(basename $cd)-${t#trajectory_}-*.zip" --clips 30 --json logs/verify_$id.json > /dev/null
      if $PY -c "import json, sys; j = json.load(open(sys.argv[1])); sys.exit(0 if j['dis_med_g1'] < 0.6 and j['zcons_med_g1'] < 0.01 and j['photo_warp_g1'] < 0.6 * j['photo_nowarp_g1'] else 1)" logs/verify_$id.json; then
        touch data/queue/done/$id
        for m in color_left depth normals segmentation; do rm -f $cd/$m/$t/frames.zip; done
        ls $cd/color_left/*/frames.zip > /dev/null 2>&1 || rm -f $cd/sensor_records.zip
        echo "$(date +%T) $id converted, verified, raw zips deleted"
      else
        echo "$(date +%T) $id VERIFY FAILED (raw kept)"; touch data/queue/done/$id.failed
      fi
    done
  done
  if grep -q ALL_DONE data/raw_midair/dl.log && [ $left = 0 ]; then echo "MIDAIR ALL CONVERTED $(date +%T)"; break; fi
  sleep 120
done
