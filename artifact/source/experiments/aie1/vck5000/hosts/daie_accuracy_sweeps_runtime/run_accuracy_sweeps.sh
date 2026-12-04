#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

START="${START:-0}"
TOTAL_COUNT="${TOTAL_COUNT:-0x100000000}"
CHUNK_COUNT="${CHUNK_COUNT:-1048576}"
DEVICE_ID="${DEVICE_ID:-2}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/results}"
LOG_DIR="${LOG_DIR:-${OUT_DIR}/logs}"
OVERWRITE="${OVERWRITE:-0}"
RESUME="${RESUME:-1}"

RUN_LOG_E="${RUN_LOG_E:-1}"
RUN_LOG_10="${RUN_LOG_10:-1}"
RUN_EXP_E="${RUN_EXP_E:-1}"
RUN_EXP_10="${RUN_EXP_10:-1}"

# These xclbins were compiled for exactly this many AIE evaluations.
readonly AIE_EVALUATION_COUNT=1048576

mkdir -p "${OUT_DIR}" "${LOG_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"
LOG_DIR="$(cd "${LOG_DIR}" && pwd)"

to_decimal() {
    python3 - "$1" <<'PY'
import sys
print(int(sys.argv[1], 0))
PY
}

START_DEC="$(to_decimal "${START}")"
TOTAL_DEC="$(to_decimal "${TOTAL_COUNT}")"
CHUNK_DEC="$(to_decimal "${CHUNK_COUNT}")"
END_DEC=$((START_DEC + TOTAL_DEC))

if (( CHUNK_DEC != AIE_EVALUATION_COUNT )); then
    echo "CHUNK_COUNT must be ${AIE_EVALUATION_COUNT}; it is fixed in these xclbins." >&2
    exit 1
fi
if (( START_DEC < 0 || TOTAL_DEC <= 0 || END_DEC > 4294967296 )); then
    echo "START and TOTAL_COUNT must describe a non-empty range inside the FP32 bit-pattern space." >&2
    exit 1
fi
if (( TOTAL_DEC % CHUNK_DEC != 0 )); then
    echo "TOTAL_COUNT must be an exact multiple of ${AIE_EVALUATION_COUNT}." >&2
    exit 1
fi

completed_rows() {
    local csv="$1"
    if [[ ! -s "${csv}" ]]; then
        echo 0
        return
    fi
    local lines
    lines="$(wc -l < "${csv}")"
    echo $((lines > 0 ? lines - 1 : 0))
}

run_one() {
    local variant="$1"
    local function="$2"
    local implementation="$3"
    local csv="${OUT_DIR}/${variant}_${function}_hw.csv"
    local log="${LOG_DIR}/${variant}_${function}_hw.log"
    local xclbin="${ROOT_DIR}/variants/${variant}/overlay_hw.xclbin"

    if [[ ! -f "${xclbin}" ]]; then
        echo "Missing xclbin: ${xclbin}" >&2
        return 1
    fi

    if [[ -e "${csv}" && "${OVERWRITE}" == "1" ]]; then
        rm -f "${csv}" "${log}"
    elif [[ -e "${csv}" && "${RESUME}" != "1" ]]; then
        echo "Refusing to overwrite ${csv}; set OVERWRITE=1 or RESUME=1." >&2
        return 1
    fi

    local rows
    rows="$(completed_rows "${csv}")"
    local current=$((START_DEC + rows * CHUNK_DEC))
    if (( current > END_DEC )); then
        echo "${variant}: existing CSV has too many rows for this range." >&2
        return 1
    fi

    {
        echo "============================================================"
        echo "DAIE hardware accuracy sweep: ${variant}"
        echo "  Function:     ${function}"
        echo "  Implementation: ${implementation}"
        echo "  Device:       ${DEVICE_ID}"
        echo "  Start:        ${START}"
        echo "  Total count:  ${TOTAL_COUNT}"
        echo "  Chunk count:  ${CHUNK_COUNT}"
        echo "  Resume rows:  ${rows}"
        echo "  CSV:          ${csv}"
        echo "============================================================"
    } | tee -a "${log}"

    while (( current < END_DEC )); do
        local current_hex
        printf -v current_hex "0x%08x" "${current}"
        echo "[driver] ${variant} start=${current_hex} count=${CHUNK_COUNT}" |
            tee -a "${log}"

        "${ROOT_DIR}/host_accuracy.exe" \
            --device "${DEVICE_ID}" \
            --xclbin "${xclbin}" \
            --function "${function}" \
            --implementation "${implementation}" \
            --library daie \
            --variant updated \
            --start "${current_hex}" \
            --total "${CHUNK_COUNT}" \
            --count "${CHUNK_COUNT}" \
            --csv "${csv}" 2>&1 | tee -a "${log}"

        current=$((current + CHUNK_DEC))
    done

    echo "[done] ${variant} $(date -Is)" | tee -a "${log}"
}

if [[ "${RUN_LOG_E}" == "1" ]]; then
    run_one log_e log ln_aie2_bf16
fi
if [[ "${RUN_LOG_10}" == "1" ]]; then
    run_one log_10 log10 log10_aie2_bf16
fi
if [[ "${RUN_EXP_E}" == "1" ]]; then
    run_one exp_e exp exp_aie2_bf16
fi
if [[ "${RUN_EXP_10}" == "1" ]]; then
    run_one exp_10 exp10 exp10_aie2_bf16
fi

echo "Done. CSV and log files are in ${OUT_DIR}"
