#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then echo "Usage: $0 EXTRACTED_IMAGES_DIRECTORY" >&2; exit 2; fi
src=$(cd "$(dirname "$0")/hosts" && pwd)
root=$(cd "$1" && pwd)
for group in hw_accuracy_bundle daie_accuracy_sweeps_runtime scalar_accuracy_sweeps; do
    mkdir -p "$root/$group"
    cp "$src/$group/"* "$root/$group/"
done
for project in invtest invtest_2 logtest exptest; do
    mkdir -p "$root/hw_accuracy_bundle/$project/sw"
done
bash "$root/hw_accuracy_bundle/rebuild_hosts.sh"
bash "$root/daie_accuracy_sweeps_runtime/rebuild_host.sh"
bash "$root/scalar_accuracy_sweeps/rebuild_host.sh"
