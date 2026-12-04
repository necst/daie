#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

START="${START:-0}"
TOTAL_COUNT="${TOTAL_COUNT:-0x100000000}"
CHUNK_COUNT="${CHUNK_COUNT:-1048576}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/full_fp32_hw_accuracy_results}"
LOG_DIR="${LOG_DIR:-${OUT_DIR}/logs}"
OVERWRITE="${OVERWRITE:-0}"
RESUME="${RESUME:-1}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

to_dec() {
    python3 - "$1" <<'PY'
import sys
print(int(sys.argv[1], 0))
PY
}

START_DEC="$(to_dec "${START}")"
TOTAL_DEC="$(to_dec "${TOTAL_COUNT}")"
CHUNK_DEC="$(to_dec "${CHUNK_COUNT}")"
END_DEC=$((START_DEC + TOTAL_DEC))

if (( CHUNK_DEC <= 0 || CHUNK_DEC > 4294967295 )); then
    echo "CHUNK_COUNT must be in 1..0xffffffff"
    exit 1
fi
if (( TOTAL_DEC <= 0 || END_DEC > 4294967296 )); then
    echo "TOTAL_COUNT must keep the range inside the FP32 bit-pattern space"
    exit 1
fi
if (( TOTAL_DEC % CHUNK_DEC != 0 )); then
    echo "TOTAL_COUNT must be an exact multiple of CHUNK_COUNT"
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
    if (( lines == 0 )); then
        echo 0
    else
        echo $((lines - 1))
    fi
}

run_one() {
    local project="$1"
    local function="$2"
    local implementation="$3"
    local library="$4"
    local variant="$5"
    local csv="${OUT_DIR}/${project}_${function}_hw.csv"
    local log="${LOG_DIR}/${project}_${function}_hw.log"

    if [[ -e "${csv}" && "${OVERWRITE}" == "1" ]]; then
        rm -f "${csv}" "${log}"
    elif [[ -e "${csv}" && "${RESUME}" != "1" ]]; then
        echo "Refusing to overwrite ${csv}; set OVERWRITE=1 or RESUME=1."
        exit 1
    fi

    local rows
    rows="$(completed_rows "${csv}")"
    local current=$((START_DEC + rows * CHUNK_DEC))
    if (( current > END_DEC )); then
        echo "${project}: existing CSV has too many rows for this range: ${csv}"
        exit 1
    fi

    {
        echo "============================================================"
        echo "Hardware sweep ${project} (${implementation})"
        echo "  Function:    ${function}"
        echo "  Start:       ${START}"
        echo "  Total count: ${TOTAL_COUNT}"
        echo "  Chunk count: ${CHUNK_COUNT}"
        echo "  Resume rows: ${rows}"
        echo "  CSV:         ${csv}"
        echo "  Started:     $(date -Is)"
        echo "============================================================"
    } | tee -a "${log}"

    while (( current < END_DEC )); do
        printf -v current_hex "0x%08x" "${current}"
        echo "[driver] ${project} start=${current_hex} count=${CHUNK_COUNT}" | tee -a "${log}"
        (
            cd "${ROOT_DIR}/${project}/sw"
            ./host_overlay.exe \
                --xclbin overlay_hw.xclbin \
                --function "${function}" \
                --implementation "${implementation}" \
                --library "${library}" \
                --variant "${variant}" \
                --start "${current_hex}" \
                --total "${CHUNK_COUNT}" \
                --count "${CHUNK_COUNT}" \
                --csv "${csv}"
        ) 2>&1 | tee -a "${log}"
        current=$((current + CHUNK_DEC))
    done

    echo "[done] ${project} $(date -Is)" | tee -a "${log}"
}

run_one invtest inv inv_aie2_bf16 daie safe
run_one invtest_2 inv "aie::inv" aie_api native
run_one logtest log2 log2_aie2_bf16 daie safe
run_one exptest exp2 exp2_aie2_bf16 daie safe

echo "Done. CSVs are in ${OUT_DIR}"
