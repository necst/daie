#!/usr/bin/env bash
set -euo pipefail

REPEAT=100
OUT_DIR="softmax_latency_runs_$(date +%Y%m%d_%H%M%S)"

usage() {
  cat <<'USAGE'
Usage:
  ./run_softmax_latency.sh [options] [example_dir ...]

Options:
  -n, --repeat N     Number of make run executions per example. Default: 100
  -o, --out-dir DIR  Directory for logs and CSV summaries.
  -h, --help         Show this help.

If no example_dir is provided, this runs:
  softmax
  softmax-daie
  softmax-daie-streaming
USAGE
}

EXAMPLES=()
while [[ $# -gt 0 ]]; do
  case "$1" in
  -n|--repeat)
    REPEAT="$2"
    shift 2
    ;;
  -o|--out-dir)
    OUT_DIR="$2"
    shift 2
    ;;
  -h|--help)
    usage
    exit 0
    ;;
  *)
    EXAMPLES+=("$1")
    shift
    ;;
  esac
done

if [[ "${#EXAMPLES[@]}" -eq 0 ]]; then
  EXAMPLES=(softmax softmax-daie softmax-daie-streaming)
fi

if ! [[ "$REPEAT" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: repeat must be a positive integer, got '$REPEAT'." >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

SUMMARY_CSV="$OUT_DIR/summary.csv"
DETAIL_CSV="$OUT_DIR/runs.csv"

echo "example,successful_runs,min_us,max_us,mean_us,avg_latency_us" > "$SUMMARY_CSV"
echo "example,run,avg_npu_time_us" > "$DETAIL_CSV"

extract_avg_us() {
  local value
  value="$(sed -nE "s/^.*Avg NPU time:[[:space:]]*([0-9.]+)us\..*$/\1/p" "$1" | tail -n 1)"
  [[ -n "$value" ]] || return 1
  printf "%s\n" "$value"
}

summarize_example() {
  local example="$1"
  local values_file="$2"

  awk -F, -v example="$example" '
    BEGIN {
      count = 0
      sum = 0
    }
    {
      value = $1 + 0
      if (count == 0 || value < min) min = value
      if (count == 0 || value > max) max = value
      sum += value
      count++
    }
    END {
      if (count == 0) {
        printf "%s,0,NA,NA,NA,NA\n", example
        exit 1
      }
      mean = sum / count
      printf "%s,%d,%.6f,%.6f,%.6f,%.6f\n", example, count, min, max, mean, mean
    }
  ' "$values_file"
}

for example_arg in "${EXAMPLES[@]}"; do
  if [[ "$example_arg" = /* ]]; then
    example_dir="$example_arg"
  else
    example_dir="$SCRIPT_DIR/$example_arg"
  fi

  example_name="$(basename "$example_dir")"
  example_log_dir="$OUT_DIR/$example_name"
  values_file="$example_log_dir/avg_us.txt"
  mkdir -p "$example_log_dir"
  : > "$values_file"

  if [[ ! -d "$example_dir" ]]; then
    echo "ERROR: missing example directory: $example_dir" >&2
    exit 2
  fi

  echo "== $example_name =="
  for run_idx in $(seq 1 "$REPEAT"); do
    log_file="$example_log_dir/run_${run_idx}.txt"
    printf "  run %d/%d ... " "$run_idx" "$REPEAT"

    if make -C "$example_dir" run > "$log_file" 2>&1; then
      if avg_us="$(extract_avg_us "$log_file")"; then
        echo "$avg_us" >> "$values_file"
        echo "$example_name,$run_idx,$avg_us" >> "$DETAIL_CSV"
        echo "${avg_us}us"
      else
        echo "failed to parse latency"
        echo "ERROR: could not parse Avg NPU time from $log_file" >&2
        exit 1
      fi
    else
      echo "make run failed"
      echo "ERROR: make run failed for $example_name on run $run_idx. See $log_file" >&2
      exit 1
    fi
  done

  summary_line="$(summarize_example "$example_name" "$values_file")"
  echo "$summary_line" >> "$SUMMARY_CSV"
  echo "$summary_line" | awk -F, '{printf "  min=%sus max=%sus mean=%sus avg_latency=%sus\n", $3, $4, $5, $6}'
done

echo
echo "Summary: $SUMMARY_CSV"
echo "Per-run data: $DETAIL_CSV"
echo "Raw logs: $OUT_DIR"
