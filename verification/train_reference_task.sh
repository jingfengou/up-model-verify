#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 {a100|a800|c500} TASK" >&2
    exit 2
fi
platform=$1
task=$2
lane=$(cd "$(dirname "$0")" && pwd -P)

if [[ $platform == c500 && -z ${UP_INSIDE_C500:-} ]]; then
    : "${UP_C500_CONTAINER_NAME:?Set UP_C500_CONTAINER_NAME to the prepared container}"
    : "${UP_C500_CONTAINER_ROOT:?Set UP_C500_CONTAINER_ROOT to its mounted run root}"
    : "${UP_C500_CONTAINER_USER:?Set UP_C500_CONTAINER_USER to the container UID:GID}"
    inner="$UP_C500_CONTAINER_ROOT/$(basename "$lane")"
    # Override prepared container defaults only for inputs supplied by the caller.
    container_env=()
    for name in UP_PYTHON UP_EXTRA_DEPS UP_GL_LIBRARY_DIR COCO_ROOT COCO_YOLO_YAML \
        IMAGENET_ROOT OBJECTS365_WEIGHTS YOLO26_BASE_WEIGHTS YOLO26_DETECT_SOURCE \
        YOLO26_CLASSIFY_SOURCE DETR_SOURCE TORCH_HOME UP_TRAIN_PORT UP_YOLOX_EXTRA_DEPS; do
        if [[ -n ${!name:-} ]]; then
            container_env+=(-e "$name=${!name}")
        fi
    done
    exec sudo -n docker exec --user "$UP_C500_CONTAINER_USER" \
        -w "$inner/$task" \
        -e "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?missing claimed GPU list}" \
        "${container_env[@]}" -e UP_INSIDE_C500=1 "$UP_C500_CONTAINER_NAME" \
        bash "$inner/train_reference_task.sh" "$platform" "$task"
fi

case "$platform" in
    a100|a800|c500) ;;
    *) echo "Unsupported platform: $platform" >&2; exit 2 ;;
esac
case "$task" in
    detect|detect-author|classify|classify-author|detr|detr-author|yolox-author) ;;
    *) echo "Unsupported task: $task" >&2; exit 2 ;;
esac

: "${UP_PYTHON:?Set UP_PYTHON to the Python executable for this run}"
py=$UP_PYTHON
cd "$lane/$task"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 YOLO_AUTOINSTALL=false
export YOLO_CONFIG_DIR="$PWD/yolo-settings" MPLCONFIGDIR="$PWD/mpl" MPLBACKEND=Agg
unset PLUGINPATH TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
export PYTHONPATH="$PWD/source${UP_EXTRA_DEPS:+:$UP_EXTRA_DEPS}${PYTHONPATH:+:$PYTHONPATH}"

if [[ -n ${UP_GL_LIBRARY_DIR:-} ]]; then
    export LD_LIBRARY_PATH="$UP_GL_LIBRARY_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

case "$task" in
    detect|detect-author)
        : "${COCO_ROOT:?Set COCO_ROOT to the local COCO dataset}"
        : "${COCO_YOLO_YAML:?Set COCO_YOLO_YAML to the local COCO config}"
        : "${YOLO26_BASE_WEIGHTS:?Set YOLO26_BASE_WEIGHTS to the local base checkpoint}"
        : "${OBJECTS365_WEIGHTS:?Set OBJECTS365_WEIGHTS to the local initialization checkpoint}"
        [[ -s $YOLO26_BASE_WEIGHTS && -s $OBJECTS365_WEIGHTS && -s $COCO_YOLO_YAML ]]
        ln -s "$YOLO26_BASE_WEIGHTS" yolo11n.pt
        if [[ $task == detect-author ]]; then
            : "${YOLO26_DETECT_SOURCE:?Set YOLO26_DETECT_SOURCE to the pinned Ultralytics checkout}"
        fi
        ;;
    classify|classify-author)
        : "${IMAGENET_ROOT:?Set IMAGENET_ROOT to the ImageNet class-folder directory}"
        : "${YOLO26_BASE_WEIGHTS:?Set YOLO26_BASE_WEIGHTS to the local base checkpoint}"
        [[ -s $YOLO26_BASE_WEIGHTS ]]
        ln -s "$YOLO26_BASE_WEIGHTS" yolo11n.pt
        if [[ $task == classify-author ]]; then
            : "${YOLO26_CLASSIFY_SOURCE:?Set YOLO26_CLASSIFY_SOURCE to the pinned Ultralytics checkout}"
        fi
        for split in train val; do
            if [[ ! -d "$IMAGENET_ROOT/$split" ]]; then
                echo "Missing ImageFolder split at $IMAGENET_ROOT/$split" >&2
                exit 1
            fi
        done
        ;;
    detr-author)
        : "${COCO_ROOT:?Set COCO_ROOT to the local COCO dataset}"
        : "${TORCH_HOME:?Set TORCH_HOME to a writable cache directory}"
        export TORCH_HOME
        ;;
    yolox-author)
        : "${COCO_ROOT:?Set COCO_ROOT to the local COCO dataset}"
        : "${UP_YOLOX_EXTRA_DEPS:?Set UP_YOLOX_EXTRA_DEPS to the pinned auxiliary packages}"
        [[ -s $UP_YOLOX_EXTRA_DEPS/loguru-0.7.3-py3-none-any.whl ]]
        mkdir -p "$PWD/author-datasets"
        ln -s "$COCO_ROOT" "$PWD/author-datasets/COCO"
        export YOLOX_DATADIR="$PWD/author-datasets"
        export PYTHONPATH="$PYTHONPATH:$UP_YOLOX_EXTRA_DEPS/loguru-0.7.3-py3-none-any.whl:$UP_YOLOX_EXTRA_DEPS"
        ;;
esac

export DEFAULT_TASKS=cls:det
if [[ $task == classify || $task == classify-author ]]; then
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
fi

if [[ $task == detr-author ]]; then
    mkdir weights
    exec "$py" -m torch.distributed.run --standalone --nproc_per_node=4 source/main.py \
        --batch_size 8 --epochs 150 --lr_drop 100 --coco_path "$COCO_ROOT" \
        --output_dir "$PWD/weights" --seed 42 --num_workers 2
elif [[ $task == yolox-author ]]; then
    exec "$py" source/tools/train.py -f "$PWD/yolox_s_post_eval.py" \
        -d 4 -b 64 --fp16 -expn from-scratch output_dir "$PWD/outputs"
elif [[ $task == detect-author || $task == classify-author ]]; then
    if [[ $task == detect-author ]]; then
        root=$YOLO26_DETECT_SOURCE
    else
        root=$YOLO26_CLASSIFY_SOURCE
    fi
    export PYTHONPATH="$root:$PYTHONPATH"
    exec "$py" -m torch.distributed.run --standalone --nproc_per_node=4 \
        "$lane/train_yolo_author.py" "$task"
else
    config=$PWD/archived-train.yaml
    if [[ $platform != c500 && $task == detect ]]; then
        # This archived config contains a resumed checkpoint. Remove only that field.
        "$py" -c 'import sys,yaml; from pathlib import Path; c=yaml.safe_load(Path(sys.argv[1]).read_text()); assert c["saver"].pop("resume_model").endswith("/ckpt_e7.pth") and not c["saver"]["auto_resume"]; Path("from-scratch.yaml").write_text(yaml.safe_dump(c,sort_keys=False))' "$config"
        config=$PWD/from-scratch.yaml
    fi
    exec "$py" -m up train --ng 4 --launch pytorch \
        --port "${UP_TRAIN_PORT:-29746}" --display 50 --config "$config" \
        --opts saver.save_dir "$PWD/weights" saver.results_dir "$PWD/results"
fi
