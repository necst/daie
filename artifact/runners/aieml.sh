#!/usr/bin/env bash
set -eo pipefail
artifact=$(cd "$(dirname "$0")/.." && pwd)
src="$artifact/source/experiments/aieml"
usage() {
  echo "Run $0 list for workload presets, modes and examples." >&2
  exit 2
}
run_primitives() {
  local host=$1 image=$2 instructions=$3 output=$4
  if [[ ${TEST:-normal} == chained ]]; then
    mkdir -- "$output"
    "$host" -x "$image" -i "$instructions" -k MLIR_AIE \
      --test chained --verify false --warmup "${WARMUP:-5}" --repeat "${REPEAT:-100}" \
      --chain-iters "${CHAIN_ITERS:-1000000}" --chain-tiles "${CHAIN_TILES:-1}" \
      --csv "$output/math3_results.csv" | tee "$output/measurements.log"
  else
    bash "$src/ivoted/run_math3_freeze_report.sh" --host "$host" \
      --xclbin "$image" --instr "$instructions" --out-dir "$output"
    python3 "$src/ivoted/normal_ulp.py" "$output"
  fi
}
activate() {
  source /opt/xilinx/xrt/setup.sh
  source "$1/bin/activate"
  site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  export MLIR_AIE_INSTALL_DIR="$site/mlir_aie" PEANO_INSTALL_DIR="$VIRTUAL_ENV/compiler/llvm-aie"
  export PATH="$MLIR_AIE_INSTALL_DIR/bin:$PATH"
  export PYTHONPATH="$MLIR_AIE_INSTALL_DIR/python:${PYTHONPATH:-}"
  export LD_LIBRARY_PATH="$MLIR_AIE_INSTALL_DIR/lib:${LD_LIBRARY_PATH:-}"
}
case "${1:-}" in
  list)
    [[ $# == 1 ]] || usage
    cat "$src/PRESETS.md"
    ;;
  setup)
    [[ $# == 2 || $# == 3 ]] || usage
    wheels=$(cd "${3:-$src/wheelhouse}" && pwd)
    (cd "$wheels" && sha256sum --quiet -c "$src/wheels.sha256")
    mkdir -- "$2"
    python3.12 -m venv "$2"
    envdir=$(cd "$2" && pwd)
    "$envdir/bin/python" -m pip install --no-index --find-links "$wheels" -r "$src/requirements.txt"
    # Extras declares a Git dependency on einspect. Both are frozen in the offline bundle.
    "$envdir/bin/python" -m pip install --no-index --find-links "$wheels" --no-deps aie-python-extras==0.0.7
    "$envdir/bin/python" -m pip install --no-index --find-links "$wheels" --only-binary=:all: --no-deps --python-version 3.10 --target "$envdir/compiler" 'llvm-aie==22.0.0.2026100501+94b320c0'
    lib="$envdir/compiler/llvm-aie/lib"
    resource=$("$lib/../bin/clang++" -print-resource-dir)
    for alias in "$lib/aie2-none-elf" "$lib/aie2-unknown-none-elf" "$resource/lib/aie2-unknown-none-elf"; do
      [[ -d "$(dirname "$alias")/aie2-none-unknown-elf" ]]
      if [[ ! -d "$alias" ]]; then ln -s aie2-none-unknown-elf "$alias"; fi
    done
    ;;
  exec)
    [[ $# -ge 3 ]] || usage
    activate "$2"
    shift 2
    exec "$@"
    ;;
  cycles)
    [[ $# == 3 || $# == 4 ]] || usage
    case "$2" in
      archived)
        [[ $# == 3 ]] || usage
        mkdir -- "$3"
        cp -R "$artifact/evidence/results/aieml/cycles/." "$3/"
        ;;
      build|fresh)
        [[ $# == 4 ]] || usage
        activate "$4"
        mkdir -- "$3"
        cp -R "$src/cycle-tests/." "$3/"
        cp "$src/exp-sweep/parse_trace.py" "$3/"
        if [[ $2 == build ]]; then export BUILD_ONLY=1; else export BUILD_ONLY=0; fi
        for suite in primitive_cc_aie2{,_remaining,_exp2_paths,_lut16}; do
          bash "$3/$suite/run.sh"
        done
        ;;
      *) usage ;;
    esac
    ;;
  applications)
    [[ $# == 4 ]] || usage
    [[ $2 == build || $2 == fresh || $2 == prebuilt ]] || usage
    mkdir -- "$3"
    for workload in softmax softmax-daie softmax-daie-unsafe entropy-daie entropy-daie-unsafe; do
      bash "$0" "$workload" "$2" "$3/$workload" "$4"
    done
    if [[ $2 != prebuilt ]]; then
      bash "$0" softmax-daie-streaming "$2" "$3/softmax-daie-streaming" "$4"
    fi
    ;;
  primitives|softmax|softmax-daie|entropy-daie|softmax-daie-unsafe|softmax-daie-streaming|entropy-daie-unsafe)
    [[ $# == 4 ]] || usage
    if [[ $2 == prebuilt ]]; then
      [[ $1 != softmax-daie-streaming ]] || usage
      activate "$4"
      mkdir -- "$3"
      cd "$3"
      tar xzf "$src/phoenix-runtime.tar.gz"
      sha256sum --quiet -c SHA256SUMS
      runtime="$PWD/$1"
      if [[ $1 == primitives ]]; then
        run_primitives "$runtime/host" "$runtime/final.xclbin" "$runtime/insts.bin" "$PWD/measurements"
      else
        "$runtime/host" -x "$runtime/final.xclbin" -i "$runtime/insts.bin" -k MLIR_AIE --verify true --warmup "${WARMUP:-0}" --iters "${REPEAT:-1}" | tee measurements.log
      fi
      exit
    fi
    case "$1:$2" in
      primitives:fresh-paper|*:build|*:fresh) ;;
      *) usage ;;
    esac
    activate "$4"
    mkdir -- "$3"
    cp -R "$src/ivoted" "$src/mlir-aie" "$src/AIEML_bf16" "$3/"
    cd "$3"
    export MLIR_AIE_PATH="$PWD/mlir-aie" LLVM_AIE_ROOT="$PEANO_INSTALL_DIR" NPU2=0
    export LIBRARY_PATH="$PEANO_INSTALL_DIR/lib/aie2-none-unknown-elf:${LIBRARY_PATH:-}"
    if [[ $1 == primitives ]]; then
      if [[ $2 == fresh-paper ]]; then
        patch --batch --forward --fuzz=0 -p1 < "$src/ivoted/table-vii-polynomials.patch"
      fi
      cd ivoted
      make all math3_test.exe > build.log 2>&1
      if [[ $2 != build ]]; then
        run_primitives "$PWD/math3_test.exe" "$PWD/build/final_daie.xclbin" "$PWD/build/insts_daie.bin" "$PWD/measurements"
      fi
    else
      workload=${1%-unsafe}
      unsafe=0
      if [[ $1 == *-unsafe ]]; then unsafe=1; fi
      cd "mlir-aie/programming_examples/ml/$workload"
      make DAIE_UNSAFE="$unsafe" all "${1%%-*}.exe" > build.log 2>&1
      if [[ $2 == fresh ]]; then
        "./${workload%%-*}.exe" -x build/final.xclbin -i build/insts.bin -k MLIR_AIE --verify true --warmup "${WARMUP:-0}" --iters "${REPEAT:-1}" | tee measurements.log
      fi
    fi
    ;;
  exp-sweep)
    sizes=(16 32 64 128 256 512 1024 2048)
    case "${2:-}" in
      archived) min=3 ;;
      build|fresh|prebuilt) min=4 ;;
      *) usage ;;
    esac
    [[ $# == "$min" || $# == $((min+1)) ]] || usage
    if [[ $# == $((min+1)) ]]; then
      case "${!#}" in 16|32|64|128|256|512|1024|2048) sizes=("${!#}");; *) usage;; esac
    fi
    case "$2" in
      archived)
        mkdir -- "$3"
        for n in "${sizes[@]}"; do cp -R "$artifact/evidence/results/aieml/figure-5/n$n" "$3/"; done
        cp "$src/exp-sweep/plot.py" "$3/"
        python3 "$3/plot.py" "${sizes[@]}"
        ref="$artifact/evidence/results/aieml/figure-5/reference.csv"
        if [[ $# == 3 ]]; then cmp "$3/summary.csv" "$ref"
        else awk -F, -v n="$4" 'NR==1 || $1==n' "$ref" | cmp "$3/summary.csv" -; fi
        ;;
      prebuilt)
        activate "$4"
        mkdir -- "$3"
        cd "$3"
        tar xzf "$src/phoenix-runtime.tar.gz"
        sha256sum --quiet -c SHA256SUMS
        mv figure-5 exp-sweep
        cd exp-sweep
        cp "$src/exp-sweep/"{parse_trace,plot}.py .
        for n in "${sizes[@]}"; do
          cp "$src/exp-sweep/"{measure.sh,summarize.py} "n$n/"
          bash "n$n/measure.sh"
        done
        python3 plot.py "${sizes[@]}"
        ;;
      fresh|build)
        activate "$4"
        mkdir -- "$3"
        cp -R "$src/exp-sweep/." "$3/"
        if [[ $2 == build ]]; then export BUILD_ONLY=1; else export BUILD_ONLY=0; fi
        bash "$3/run.sh" "${sizes[@]}"
        ;;
      *) usage ;;
    esac
    ;;
  *) usage ;;
esac
