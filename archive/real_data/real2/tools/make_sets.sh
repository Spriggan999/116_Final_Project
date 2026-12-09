#!/usr/bin/env bash
# (Re)build set folders of symlinks (split by sequence) + /tmp/learned-<uid>/feeds/<set> links for hosteval.py / evalreal.py.
R=/var/tmp/realism-94445/real2; A=$R/feeds/all; S=$R/feeds/sets; L=/tmp/learned-$(id -u)/feeds
declare -A SET
SET[real-euroc-vr-dev]="euroc-V1_01_easy euroc-V1_03_difficult"
SET[real-euroc-vr-test]="euroc-V2_01_easy euroc-V2_03_difficult"
SET[real-uzh-dev]="uzh-indoor_forward_3 uzh-indoor_forward_6 uzh-outdoor_forward_1"
SET[real-uzh-test]="uzh-indoor_forward_7 uzh-indoor_forward_10 uzh-indoor_45_2"
SET[real-m3ed-dev]="m3ed-forest_into_forest_1 m3ed-indoor_flight_1"
SET[real-m3ed-test]="m3ed-forest_into_forest_2 m3ed-indoor_flight_2 m3ed-forest_up_down"
for s in "${!SET[@]}"; do
  rm -rf $S/$s; mkdir -p $S/$s
  for p in ${SET[$s]}; do for d in $A/$p-[0-9][0-9]; do [ -f $d/frames.g8 ] && ln -sfn ../../all/$(basename $d) $S/$s/; done; done
  ln -sfn $S/$s $L/$s
  echo "$s: $(ls $S/$s | wc -l) flights"
done
for g in dev test; do  # union sets
  rm -rf $S/real2-$g; mkdir -p $S/real2-$g
  for s in real-euroc-vr-$g real-m3ed-$g; do   # UZH (racing, 4-7 m/s) kept out: stress set only
    for d in $S/$s/*; do [ -e $d ] && ln -sfn ../../all/$(basename $d) $S/real2-$g/; done; done
  ln -sfn $S/real2-$g $L/real2-$g; echo "real2-$g: $(ls $S/real2-$g | wc -l) flights"
done
