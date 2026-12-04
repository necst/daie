#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${XCL_EMULATION_MODE:-}" ]]; then
    echo 'Unset XCL_EMULATION_MODE: this runner is for hardware.' >&2
    exit 1
fi
DEVICE_ID="${DEVICE_ID:-0}"
START="${START:-0}"
TOTAL_COUNT="${TOTAL_COUNT:-0x100000000}"
FUNCTIONS="${FUNCTIONS:-log log2 log10 exp exp2 exp10}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/results}"
mkdir -p "${OUT_DIR}"
read -r START_DEC END_DEC < <(python3 - "${START}" "${TOTAL_COUNT}" "${CHUNK_COUNT:-1048576}" <<'PY'
import sys
s, n, c = (int(v, 0) for v in sys.argv[1:])
if c != 1048576:
    raise SystemExit('CHUNK_COUNT is fixed at 1048576 by these images')
if s < 0 or n <= 0 or s+n > 2**32 or n % 1048576:
    raise SystemExit('Range must be within FP32 bit space; count must be a multiple of 1048576')
print(s, s+n)
PY
)
for function in ${FUNCTIONS}; do
    reference_function="${function}"
    case "${function}" in
        log) impl=logf ;;
        log2) impl=logf_times_log2e ;;
        log10) impl=log10f ;;
        exp) impl=expf ;;
        exp2) impl=expf_times_ln2 ;;
        exp2_pow) impl=powf_2; reference_function=exp2 ;;
        exp10) impl=expf_times_ln10 ;;
        *) echo "Unsupported function: ${function}" >&2; exit 1 ;;
    esac
    xclbin="${ROOT_DIR}/variants/${function}/hw/overlay_hw.xclbin"
    [[ -s "${xclbin}" ]] || { echo "Missing ${xclbin}" >&2; exit 1; }
    csv="${OUT_DIR}/${function}_scalar_hw.csv"
    # Resume only verified contiguous rows, never infer progress from line count.
    current="$(python3 - "${csv}" "${START_DEC}" "${END_DEC}" "${reference_function}" "${impl}" "${xclbin}" "${ROOT_DIR}/host_accuracy.exe" <<'PY'
import csv, hashlib, json, pathlib, sys
p, start, end, func, impl, image, host = sys.argv[1:]
current, end = int(start), int(end)
manifest = pathlib.Path(p).with_suffix('.manifest.json')
expected = dict(start=int(start), function=func, implementation=impl,
                count=1048576, xclbin_sha256=hashlib.sha256(pathlib.Path(image).read_bytes()).hexdigest(),
                host_sha256=hashlib.sha256(pathlib.Path(host).read_bytes()).hexdigest())
if manifest.exists():
    if json.loads(manifest.read_text()) != expected:
        raise SystemExit('Run manifest differs; use a new OUT_DIR: '+str(manifest))
else:
    if pathlib.Path(p).exists():
        raise SystemExit('Existing CSV has no manifest; use a new OUT_DIR: '+p)
    manifest.write_text(json.dumps(expected, indent=2)+'\n')
if pathlib.Path(p).exists():
    with open(p, newline='') as f:
        for row in csv.DictReader(f):
            if (row['function'] != func or row['library'] != 'aie-libm'
                or row['implementation'] != impl
                or int(row['start_bits'], 0) != current or int(row['count']) != 1048576):
                raise SystemExit('Existing CSV is incompatible or noncontiguous: '+p)
            current += 1048576
if current > end:
    raise SystemExit('Existing CSV exceeds requested range: '+p)
print(current)
PY
)"
    while (( current < END_DEC )); do
        timeout "${CHUNK_TIMEOUT:-600}" "${ROOT_DIR}/host_accuracy.exe" \
            --device "${DEVICE_ID}" --xclbin "${xclbin}" \
            --function "${reference_function}" --implementation "${impl}" \
            --library aie-libm --variant scalar \
            --start "${current}" --total 1048576 --count 1048576 \
            --csv "${csv}" 2>&1 | tee -a "${OUT_DIR}/${function}.log"
        current=$((current + 1048576))
    done
done
python3 "${ROOT_DIR}/summarize_results.py" "${OUT_DIR}"
