#!/usr/bin/env bash
set -u -o pipefail

# Bash-only report runner for math3_test. It uses the existing C/C++ host binary
# and shell/awk processing; no Python is required.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

HOST="${HOST:-}"
XCLBIN="${XCLBIN:-build/final_daie.xclbin}"
INSTR="${INSTR:-build/insts_daie.bin}"
KERNEL="${KERNEL:-MLIR_AIE}"
TEST="${TEST:-normal}"
WARMUP="${WARMUP:-100}"
REPEAT="${REPEAT:-10000}"
THRESHOLD="${THRESHOLD:-3}"
OUT_DIR="${OUT_DIR:-math3_freeze_report}"

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --host PATH        math3_test executable. Default: ./math3_test or ./math3_test.exe
  --xclbin PATH      XCLBIN path. Default: $XCLBIN
  --instr PATH       instruction binary path. Default: $INSTR
  --kernel NAME      XRT kernel name. Default: $KERNEL
  --test NAME        math3 test mode. Default: $TEST
  --warmup N         warmup repetitions. Default: $WARMUP
  --repeat N         measured repetitions. Default: $REPEAT
  --threshold N      ULP threshold. Default: $THRESHOLD
  --out-dir DIR      output directory. Default: $OUT_DIR
  -h, --help         show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --xclbin) XCLBIN="$2"; shift 2 ;;
    --instr) INSTR="$2"; shift 2 ;;
    --kernel) KERNEL="$2"; shift 2 ;;
    --test) TEST="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --repeat|--iters) REPEAT="$2"; shift 2 ;;
    --threshold) THRESHOLD="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR"
RESULTS_CSV="$OUT_DIR/math3_results.csv"
ERROR_CSV="$OUT_DIR/math3_error_details.csv"
STDOUT_TXT="$OUT_DIR/math3_stdout.txt"
RANGES_CSV="$OUT_DIR/ulp_gt3_ranges.csv"
SAFE_CSV="$OUT_DIR/safe_accuracy.csv"
REPORT_TEX="$OUT_DIR/report.tex"
BAD_TSV="$OUT_DIR/ulp_gt3_rows.tsv"
OP_BAD_TSV="$OUT_DIR/ulp_gt3_inputs_by_op.tsv"

: > "$STDOUT_TXT"

NEED_BUILD=0
if [[ -z "$HOST" ]]; then
  if [[ -x "$SCRIPT_DIR/math3_test" ]]; then
    HOST="$SCRIPT_DIR/math3_test"
  elif [[ -x "$SCRIPT_DIR/math3_test.exe" ]]; then
    HOST="$SCRIPT_DIR/math3_test.exe"
  elif command -v math3_test >/dev/null 2>&1; then
    HOST="$(command -v math3_test)"
  else
    HOST="$SCRIPT_DIR/math3_test.exe"
    NEED_BUILD=1
  fi
fi

if [[ ! -x "$HOST" ]]; then
  NEED_BUILD=1
fi

if [[ ! -s "$XCLBIN" || ! -s "$INSTR" ]]; then
  echo "Missing XCLBIN or instruction file:" | tee -a "$STDOUT_TXT"
  echo "  XCLBIN: $XCLBIN" | tee -a "$STDOUT_TXT"
  echo "  INSTR : $INSTR" | tee -a "$STDOUT_TXT"
  if [[ "$XCLBIN" == "build/final_daie.xclbin" && "$INSTR" == "build/insts_daie.bin" ]]; then
    NEED_BUILD=1
  else
    echo "ERROR: custom artifact paths are missing. Build them first or pass valid --xclbin and --instr." >&2
    exit 1
  fi
fi

if [[ "$NEED_BUILD" -ne 0 ]]; then
  echo "Attempting to build default artifacts with: make all math3_test.exe" | tee -a "$STDOUT_TXT"
  set +e
  make all math3_test.exe >> "$STDOUT_TXT" 2>&1
  BUILD_RC=$?
  set -e
  if [[ "$BUILD_RC" -ne 0 ]]; then
    echo "ERROR: make failed with exit code $BUILD_RC. See $STDOUT_TXT" >&2
    exit "$BUILD_RC"
  fi
fi

if [[ ! -x "$HOST" || ! -s "$XCLBIN" || ! -s "$INSTR" ]]; then
  echo "ERROR: required artifacts are missing after build." >&2
  echo "  HOST  : $HOST" >&2
  echo "  XCLBIN: $XCLBIN" >&2
  echo "  INSTR : $INSTR" >&2
  echo "See $STDOUT_TXT" >&2
  exit 1
fi

CMD=(
  "$HOST"
  -x "$XCLBIN"
  -i "$INSTR"
  -k "$KERNEL"
  --test "$TEST"
  --warmup "$WARMUP"
  --repeat "$REPEAT"
  --csv "$RESULTS_CSV"
  --error-csv "$ERROR_CSV"
  --verify true
)

{
  printf 'COMMAND:'
  printf ' %q' "${CMD[@]}"
  printf '\n\n'
} >> "$STDOUT_TXT"

set +e
"${CMD[@]}" >> "$STDOUT_TXT" 2>&1
RC=$?
set -e
printf '\nRETURN_CODE: %d\n' "$RC" >> "$STDOUT_TXT"

if [[ ! -s "$RESULTS_CSV" || ! -s "$ERROR_CSV" ]]; then
  echo "ERROR: missing output CSVs. See $STDOUT_TXT" >&2
  exit 1
fi

# Rows with ULP above threshold: impl op raw ulp input.
awk -F, -v threshold="$THRESHOLD" '
NR == 1 { for (i = 1; i <= NF; ++i) h[$i] = i; next }
($h["ulp"] + 0) > threshold { print $h["impl"] "\t" $h["op"] "\t" ($h["input_raw"] + 0) "\t" ($h["ulp"] + 0) "\t" $h["input"] }
' "$ERROR_CSV" > "$BAD_TSV"

awk -F '\t' '{ print $2 "\t" $3 }' "$BAD_TSV" | sort -u > "$OP_BAD_TSV"

{
  echo 'impl,op,count,unique_inputs,input_raw_ranges,max_ulp,max_input_raw,max_input'
  sort -t $'\t' -k1,1 -k2,2 -k3,3n "$BAD_TSV" | awk -F '\t' '
function hx(v) { return sprintf("0x%04x", v + 0) }
function flush(    range) {
  if (count == 0) return
  range = ranges
  if (range != "") range = range "; "
  range = range hx(start) (start == prev ? "" : "-" hx(prev))
  print cur_impl "," cur_op "," count "," unique "," range "," max_ulp "," hx(max_raw) "," max_input
}
BEGIN { cur_impl = ""; count = 0 }
{
  impl=$1; op=$2; raw=$3+0; ulp=$4+0; input=$5
  key=impl SUBSEP op
  if (cur_impl != "" && (impl != cur_impl || op != cur_op)) flush()
  if (impl != cur_impl || op != cur_op) {
    cur_impl=impl; cur_op=op; count=0; unique=0; ranges=""; start=raw; prev=raw; max_ulp=-1; max_raw=raw; max_input=input; delete seen
  }
  count++
  if (!(raw in seen)) { seen[raw]=1; unique++ }
  if (raw == prev || raw == prev + 1) {
    prev = raw
  } else {
    ranges = ranges (ranges == "" ? "" : "; ") hx(start) (start == prev ? "" : "-" hx(prev))
    start = prev = raw
  }
  if (ulp > max_ulp) { max_ulp=ulp; max_raw=raw; max_input=input }
}
END { flush() }
'
} > "$RANGES_CSV"

awk -F, -v opbad="$OP_BAD_TSV" '
BEGIN {
  OFS=",";
  while ((getline line < opbad) > 0) { split(line, p, "\t"); bad[p[1] SUBSEP p[2]] = 1; excluded[p[1]]++ }
  split("default daie_unsafe daie", impls, " ")
  split("inv log2 ln log10 exp2 exp_e exp10", ops, " ")
}
NR == 1 { for (i = 1; i <= NF; ++i) h[$i] = i; next }
{
  impl=$h["impl"]; op=$h["op"]; raw=$h["input_raw"]+0
  if ((op SUBSEP raw) in bad) next
  key=impl SUBSEP op
  n[key]++; sum[key]+=$h["ulp"]+0; exact[key]+=$h["raw_match"]+0
  if (($h["ulp"]+0) > max[key]) max[key]=$h["ulp"]+0
}
END {
  print "impl","op","safe_samples","excluded_inputs_for_op","exact_raw_matches","exact_raw_pct","avg_ulp","max_ulp"
  for (ii=1; ii<=3; ++ii) for (oi=1; oi<=7; ++oi) {
    key=impls[ii] SUBSEP ops[oi]
    avg=(n[key] ? sum[key]/n[key] : 0)
    pct=(n[key] ? 100.0*exact[key]/n[key] : 0)
    print impls[ii],ops[oi],n[key]+0,excluded[ops[oi]]+0,exact[key]+0,sprintf("%.4f",pct),sprintf("%.6g",avg),sprintf("%.6g",max[key]+0)
  }
}' "$ERROR_CSV" > "$SAFE_CSV"

escape_awk='function esc(s) { gsub(/\\/, "\\textbackslash{}", s); gsub(/_/, "\\_", s); gsub(/%/, "\\%", s); gsub(/&/, "\\\\&", s); gsub(/#/, "\\#", s); return s }'

{
  echo '% Generated by run_math3_freeze_report.sh'
  echo '% Requires: \usepackage{booktabs}'
  echo '\paragraph{Run configuration.}'
  echo "Test \texttt{$TEST}; warmup $WARMUP; measured repetitions $REPEAT; ULP threshold $>$ $THRESHOLD."
  echo
  echo '\paragraph{Performance and full-domain accuracy.}'
  echo '\begin{tabular}{llrrrrrrr}'
  echo '\toprule'
  echo 'impl & op & AIE us & CPU us & CPU/AIE & avg ULP & med ULP & max ULP & errors \\'
  echo '\midrule'
  awk -F, "$escape_awk"' NR>1 {printf "%s & %s & %.3f & %.3f & %.4f & %.6g & %.6g & %.6g & %s \\\\\n", esc($1),esc($2),$4,$5,$6,$16,$17,$19,$11}' "$RESULTS_CSV"
  echo '\bottomrule'
  echo '\end{tabular}'
  echo
  echo '\paragraph{Where ULP errors above threshold arise.}'
  echo '\begin{tabular}{llrlrr}'
  echo '\toprule'
  echo 'impl & op & count & input raw ranges & max ULP & max input \\'
  echo '\midrule'
  awk -F, "$escape_awk"' NR>1 {printf "%s & %s & %s & %s & %s & %s \\\\\n", esc($1),esc($2),$3,esc($5),$6,esc($7)}' "$RANGES_CSV"
  echo '\bottomrule'
  echo '\end{tabular}'
  echo
  echo '\paragraph{Accuracy after excluding those ranges.}'
  echo '\begin{tabular}{llrrrrr}'
  echo '\toprule'
  echo 'impl & op & samples & excluded & avg ULP & max ULP & exact raw \\'
  echo '\midrule'
  awk -F, "$escape_awk"' NR>1 {printf "%s & %s & %s & %s & %.6g & %.6g & %s\\%% \\\\\n", esc($1),esc($2),$3,$4,$7,$8,$6}' "$SAFE_CSV"
  echo '\bottomrule'
  echo '\end{tabular}'
  echo
  echo '\paragraph{Comments.}'
  echo '\begin{itemize}'
  echo "\item The safe range is defined per operation by excluding every input that produces ULP $>$ $THRESHOLD in any implementation."
  awk -F, "$escape_awk"' NR>1 {printf "\\item %s/%s has ULP > threshold on %s inputs, in raw ranges %s.\n", esc($1),esc($2),$3,esc($5)}' "$RANGES_CSV"
  if [[ "$RC" -ne 0 ]]; then
    echo "\item math3\_test returned $RC because verification errors were present; CSV generation still completed."
  fi
  echo '\end{itemize}'
} > "$REPORT_TEX"

echo "Wrote $RESULTS_CSV"
echo "Wrote $ERROR_CSV"
echo "Wrote $RANGES_CSV"
echo "Wrote $SAFE_CSV"
echo "Wrote $REPORT_TEX"
echo "Wrote $STDOUT_TXT"
if [[ "$RC" -ne 0 ]]; then
  echo "math3_test returned $RC; report generation still completed."
fi
