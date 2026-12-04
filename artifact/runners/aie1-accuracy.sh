#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 || ! $1 =~ ^(build|smoke|full)$ ]]; then
  echo "Usage: $0 {build|smoke|full} VERSAL_SOURCE_OR_RUNTIME_DIRECTORY NEW_OUTPUT" >&2
  exit 2
fi
mode=$1
root=$(cd "$2" && pwd)
mkdir -- "$3"
out=$(cd "$3" && pwd)
basic=hw_accuracy_bundle
updated=daie_accuracy_sweeps_runtime
if [[ $mode == build ]]; then
  # Use a clean project checkout. Its Makefiles write intermediate files in place.
  cp -R "$root/$basic" "$root/$updated" "$out/"
  export DAIE_AIE_FP32_DIR="${DAIE_AIE_FP32_DIR:-$HOME/DAIE/AIE_fp32}"
  for project in invtest invtest_2 logtest exptest logtest_e logtest_10 exptest_e exptest_10; do
    case "$project" in
      logtest_e|logtest_10|exptest_e|exptest_10)
        count=1048576
        variant=${project/test/}
        image="$out/$updated/variants/$variant/overlay_hw.xclbin"
        ;;
      *)
        count=16777216
        image="$out/$basic/$project/sw/overlay_hw.xclbin"
        ;;
    esac
    make -C "$root/$project" TARGET=hw DAIE_ACCURACY_EVAL_COUNT="$count" build_hw >"$out/$project-build.log" 2>&1
    # The packaged host consumes the hardware image directly.
    cp --remove-destination "$root/$project/hw/overlay_hw.xclbin" "$image"
  done
  bash "$out/$basic/rebuild_hosts.sh"
  bash "$out/$updated/rebuild_host.sh"
else
  total=0x100000000
  for bundle in "$basic" "$updated"; do
    if [[ $bundle == "$basic" ]]; then
      count=16777216
      driver=run_hw_accuracy_sweeps.sh
    else
      count=1048576
      driver=run_accuracy_sweeps.sh
    fi
    if [[ $mode == smoke ]]; then total=$count; fi
    OUT_DIR="$out/$bundle" START=0 CHUNK_COUNT="$count" TOTAL_COUNT="$total" \
      bash "$root/$bundle/$driver"
  done
fi
