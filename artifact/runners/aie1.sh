#!/usr/bin/env bash
set -euo pipefail
artifact=$(cd "$(dirname "$0")/.." && pwd)
if [[ $# != 3 || $1 != primitive-cycles || ! $2 =~ ^(archived|fresh)$ ]]; then
  echo "Usage: $0 primitive-cycles {archived|fresh} NEW_OUTPUT_DIRECTORY" >&2
  exit 2
fi
mkdir -- "$3"
cd "$3"
source_dir="$artifact/source/experiments/aie1/primitive_cc"
reference="$artifact/evidence/results/aie1/table-vi"
cp -R "$source_dir/src" "$source_dir/latency_ranges.py" .
if [[ $2 == archived ]]; then
  tar xzf "$reference/simulator-evidence.tar.gz"
  python3 latency_ranges.py summarize
else
  # Vitis 2022.2 uses a bundled host compiler. On Debian multiarch hosts
  # expose the kernel asm headers without mixing host libc into AIE kernels.
  if [[ ! -e /usr/include/asm/errno.h && -f /usr/include/x86_64-linux-gnu/asm/errno.h ]]; then
    mkdir host-headers
    ln -s /usr/include/x86_64-linux-gnu/asm host-headers/asm
    export CPLUS_INCLUDE_PATH="$PWD/host-headers${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
  fi
  python3 latency_ranges.py run
fi
cmp latency_ranges/summary.csv "$reference/latency_ranges/summary.csv"
