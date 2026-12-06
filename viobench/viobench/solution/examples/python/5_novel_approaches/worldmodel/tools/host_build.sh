#!/usr/bin/env bash
# host_build.sh NAME [-D...]   host replay binary $WM_ROOT/bin/host_NAME (solution.cpp + host_run.cpp, CMakeLists flags)
set -e; cd "$(dirname "$0")/.."
N=../../../../runtime/native; ROOT=${WM_ROOT:-/var/tmp/realism-$(id -u)/wm}; mkdir -p $ROOT/bin
name=$1; shift
g++ -O2 -std=c++17 -I$N -I. $(tools/flags.sh) "$@" solution.cpp tools/host_run.cpp -o $ROOT/bin/host_$name
echo $ROOT/bin/host_$name
