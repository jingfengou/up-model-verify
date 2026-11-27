#!/usr/bin/env bash
set -euo pipefail
: "${LANE_ROOT:?}" "${SOURCE:?}" "${PY:?}" "${COCO:?}" "${GPU_UUIDS:?}"
[[ $# -eq 3 && $1 == r0a0 && $3 == r1a1 && ( $2 == r1a0 || $2 == r0a1 ) ]]
[[ $(findmnt -T "$LANE_ROOT" -nro FSTYPE) == fuse.quarkfs_client* ]]
export CUDA_VISIBLE_DEVICES="$GPU_UUIDS" CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$SOURCE:$LANE_ROOT"
export PLUGINPATH=yolox_factorial_hook
export MPLCONFIGDIR="$LANE_ROOT/matplotlib"
cd "$LANE_ROOT"
IFS=, read -ra gpus <<< "$GPU_UUIDS"
[[ ${#gpus[@]} -eq 4 ]]
for gpu in "${gpus[@]}"; do
    idx=$(nvidia-smi -i "$gpu" --query-gpu=index --format=csv,noheader,nounits)
    for lock in "/workspace/up-rearchitecture-gpu-$idx.lock" "/tmp/up_training_$gpu.lock" "/tmp/pavg_training_$gpu.lock" "/tmp/pavg_acceleration_$gpu.lock"; do
        exec {fd}>>"$lock"
        flock -n "$fd" || { echo "GPU lock is in use: $gpu"; exit 1; }
    done
done
for arm in "$@"; do
    for gpu in "${gpus[@]}"; do
        [[ -z $(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits) ]]
        (( $(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) <= 64 ))
    done
    (( $(df -P -k "$LANE_ROOT" | awk 'END{print $4}') > 6*1024*1024 ))
    mkdir "$LANE_ROOT/$arm"
    cd "$LANE_ROOT/$arm"
    ln -s "$COCO" coco
    date -u +"%FT%TZ start $arm"
    nice -n 5 "$PY" -m up train --config "$LANE_ROOT/configs/$arm.yaml" --ng 4 --launch pytorch --display 20 > train.log 2>&1
    "$PY" "$LANE_ROOT/yolox_short_factorial.py" finish "$LANE_ROOT/$arm" "$LANE_ROOT/r0a0"
    date -u +"%FT%TZ finished $arm"
done
