#!/usr/bin/env bash
# Prepare a benchmark, run its accuracy or timing experiment, or evaluate a checkpoint.
set -euo pipefail

usage() {
  echo 'Usage: main_experiment.sh {install|prepare|prepare-sources|prepare-inference|config} TASK | run TASK [accuracy|efficiency] --ng COUNT | evaluate TASK CHECKPOINT --ng COUNT' >&2
  exit 2
}
[[ $# -ge 2 ]] || usage
action=$1
task=$2
shift 2
mode=accuracy
if [[ $action == run || $action == evaluate ]]; then
  if [[ $action == evaluate ]]; then
    [[ $# == 3 ]] || usage
    checkpoint=$1
    shift
  elif [[ ${1:-} == accuracy || ${1:-} == efficiency ]]; then
    mode=$1
    shift
  fi
  [[ $# == 2 && $1 == --ng && $2 =~ ^[1-9][0-9]*$ ]] || usage
  devices=$2
else
  [[ $# == 0 ]] || usage
fi
verify=$(cd "$(dirname "$0")/.." && pwd -P)
up="$verify/vendor/UP-MultiVendor"
cfg="$verify/configs/recipes"
case "$task" in
  resnet50)   cfg="$cfg/resnet50_fair_native.yaml" ;;
  yolox-s)    cfg="$cfg/yolox_s_megvii_aligned.yaml" ;;
  yolo26-det) cfg="$cfg/yolo26s_detect.yaml" ;;
  yolo26-cls) cfg="$cfg/yolo26s_classify.yaml" ;;
  detr)       cfg="$cfg/detr_r50.yaml" ;;
  *) usage ;;
esac
cfg=$(realpath -e "${UP_BENCH_CONFIG:-$cfg}")
if [[ $action == config ]]; then printf '%s\n' "$cfg"; exit; fi
work=${UP_BENCH_ROOT:-"$verify"}
mkdir -p "$work"
work=$(cd "$work" && pwd -P)
export IMAGENET_ROOT="$work/data/imagenet" UP_IMAGENET_ROOT="$work/data/imagenet"
export COCO_ROOT="$work/data/coco" COCO_YOLO_YAML="$work/data/coco/coco.yaml"
export OBJECTS365_WEIGHTS="$work/weights/yolo26s-objv1-150.pt"
export DETR_SOURCE="$verify/vendor/detr"
export YOLO26_DETECT_SOURCE="$verify/vendor/yolo26-detect"
export YOLO26_CLASSIFY_SOURCE="$verify/vendor/yolo26-classify"
export PYTHONPATH="$up${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$work/torch"
export DEFAULT_TASKS=cls:det YOLO_AUTOINSTALL=false MPLBACKEND=Agg

download() {
  local url=$1 path=$2
  if [[ ! -s "$path" ]]; then
    curl --fail --location --retry 3 "$url" -o "$path.part"
    mv "$path.part" "$path"
  fi
}

install_env() {
  : "${VIRTUAL_ENV:?Activate the task virtual environment first}"
  prepare_model_source
  bash "$verify/install.sh" "$PLATFORM"
  if [[ $task == resnet50 || $task == yolo26-cls ]]; then
    python -m pip install -r "$verify/requirements/imagenet-data.txt"
  fi
  install_model_deps
}

prepare_model_source() {
  local modules=(vendor/UP-MultiVendor)
  case "$task" in
    detr) modules+=(vendor/detr) ;;
    yolo26-det) modules+=(vendor/yolo26-detect) ;;
    yolo26-cls) modules+=(vendor/yolo26-classify) ;;
  esac
  local trusted=(-c "safe.directory=$verify") module
  for module in "${modules[@]}"; do trusted+=(-c "safe.directory=$verify/$module"); done
  git "${trusted[@]}" -c core.autocrlf=false -C "$verify" submodule update --init -- "${modules[@]}"
}

install_model_deps() (
  if [[ $task == yolo26-* ]]; then
    local src=$YOLO26_DETECT_SOURCE
    if [[ $task == yolo26-cls ]]; then src=$YOLO26_CLASSIFY_SOURCE; fi
    local pins
    pins=$(mktemp)
    trap 'rm -f -- "$pins"' EXIT
    python -c 'from importlib.metadata import version; print("torch==" + version("torch")); print("torchvision==" + version("torchvision"))' > "$pins"
    python -m pip install -c "$pins" -r "$up/requirements/runtime.txt" \
      -r "$up/requirements/yolo26.txt" -e "$src"
  fi
)

prepare() {
  mkdir -p "$work"/{downloads,weights,data}
  prepare_model_source
  local assets=https://github.com/ultralytics/assets/releases/download
  if [[ $task == yolo26-* ]]; then
    download "$assets/v8.3.0/yolo11n.pt" "$work/weights/yolo11n.pt"
  fi
  if [[ $task == resnet50 || $task == yolo26-cls ]]; then
    hf download ILSVRC/imagenet-1k --repo-type dataset --revision 49e2ee26f3810fb5a7536bbf732a7b07389a47b5 \
      --include 'data/train-*.parquet' 'data/validation-*.parquet' --local-dir "$work/downloads/ilsvrc"
    python "$verify/scripts/prepare_imagenet.py" "$work/downloads/ilsvrc/data" "$IMAGENET_ROOT"
    return
  fi
  local bucket=https://s3.amazonaws.com/images.cocodataset.org split
  mkdir -p "$COCO_ROOT/images"
  for split in train2017 val2017; do
    download "$bucket/zips/$split.zip" "$work/downloads/$split.zip"
    unzip -nq "$work/downloads/$split.zip" -d "$COCO_ROOT/images"
    if [[ ! -e "$COCO_ROOT/$split" ]]; then ln -s "images/$split" "$COCO_ROOT/$split"; fi
  done
  download "$bucket/annotations/annotations_trainval2017.zip" "$work/downloads/annotations.zip"
  unzip -nq "$work/downloads/annotations.zip" -d "$COCO_ROOT"
  if [[ $task == yolo26-det ]]; then
    download "$assets/v0.0.0/coco2017labels-segments.zip" "$work/downloads/labels.zip"
    unzip -nq "$work/downloads/labels.zip" 'coco/labels/*' coco/train2017.txt coco/val2017.txt -d "$work/data"
    test -s "$COCO_ROOT/val2017.txt"
    python - "$YOLO26_DETECT_SOURCE/ultralytics/cfg/datasets/coco.yaml" <<'PY'
import os, sys
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
cfg["path"] = os.environ["COCO_ROOT"]
cfg.pop("download", None)
Path(os.environ["COCO_YOLO_YAML"]).write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
    download "$assets/v8.4.0/yolo26s-objv1-150.pt" "$OBJECTS365_WEIGHTS"
    echo "9d879c1bf2f79703d0b6175220fb113c6d8b700d61d30fcf4e37a664911933f0  $OBJECTS365_WEIGHTS" | sha256sum -c -
  elif [[ $task == detr ]]; then
    python -c 'from torchvision.models import ResNet50_Weights as W; W.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)'
  fi
}

if [[ $action == prepare-sources ]]; then
  exec 9>"$work/.prepare.lock"; flock 9; prepare_model_source; exit
fi
: "${PLATFORM:?Set PLATFORM to the registered UP runtime platform name}"
# The same name is also a single directory under runs/.
case "$PLATFORM" in
  .|..|*/*) echo 'PLATFORM must be a single directory name' >&2; exit 2 ;;
esac
case "$action" in
  install) install_env; exit ;;
  prepare-inference) exec 9>"$work/.prepare.lock"; flock 9; prepare_model_source; install_model_deps; exit ;;
  prepare) exec 9>"$work/.prepare.lock"; flock 9; prepare; exit ;;
  run) ;;
  evaluate) best=$(realpath "$checkpoint"); test -s "$best" ;;
  *) usage ;;
esac
mkdir -p "$work/runs/$PLATFORM"
run=$(mktemp -d "$work/runs/$PLATFORM/$task-XXXXXXXX")
echo "Run directory: $run"
cd "$run"
export UP_FAIR_OUTPUT_ROOT="$run/outputs" YOLO_CONFIG_DIR="$run/yolo-settings"
if [[ $task == yolo26-* ]]; then mkdir -p "$YOLO_CONFIG_DIR/Ultralytics"; fi
if [[ $task == yolox-s ]]; then ln -s "$COCO_ROOT" coco; fi
if [[ $task == yolo26-* ]]; then ln -s "$work/weights/yolo11n.pt" .; fi
if [[ $task == yolo26-cls ]]; then export CUBLAS_WORKSPACE_CONFIG=:4096:8; fi
git -c safe.directory="$up" -C "$up" rev-parse HEAD > up-commit.txt
git -c safe.directory="$verify" -C "$verify" rev-parse HEAD > verify-commit.txt
python -m pip freeze > environment.txt
if [[ $action == evaluate ]]; then
  metric=coco; images="$COCO_ROOT/val2017"; annotations="$COCO_ROOT/annotations/instances_val2017.json"
  opts=(runtime.platform "$PLATFORM")
  case "$task" in
    resnet50|yolo26-cls) metric=imagenet; images="$IMAGENET_ROOT/val"; annotations="$IMAGENET_ROOT/meta/val.txt" ;;
    yolo26-det) opts+=(dataset.recipe.conf 0.001) ;;
  esac
  python -m up inference --ng "$devices" --config "$cfg" --ckpt "$best" --img_path "$images" \
    --batch-size 8 --output predictions.jsonl --opts "${opts[@]}"
  python -m up eval "$metric" --predictions predictions.jsonl --annotations "$annotations" | tee eval.log
  exit
fi
if [[ $action == run && $mode == efficiency ]]; then
  python - "$verify/configs/recipes/efficiency.yaml" "$cfg" "$PLATFORM" "$devices" <<'PY'
import sys
from pathlib import Path
import yaml

profile, recipe, platform, count = sys.argv[1:]
devices = int(count)
job = yaml.safe_load(Path(profile).read_text())
mounts = {p.name: str(p.resolve(strict=True)) for p in Path.cwd().iterdir() if p.is_symlink()}
job.update(recipe=recipe, platform=platform, gpus=devices, output=".", mounts=mounts)
Path("experiment.yaml").write_text(yaml.safe_dump(job, sort_keys=False))
PY
  python "$verify/run.py" experiment.yaml --up-root "$up" 2>&1 | tee train.log
  results=(efficiency-*/efficiency.json)
  [[ ${#results[@]} == 1 && -s ${results[0]} ]]
  ln -s "${results[0]}" efficiency.json
  echo "Efficiency: $run/efficiency.json"
  exit 0
fi
if [[ $action == run ]]; then
  bash "$up/scripts/train.sh" "$devices" "$cfg" --opts runtime.platform "$PLATFORM" \
    saver.save_dir "$run/outputs/checkpoints" saver.results_dir "$run/outputs/results" 2>&1 | tee train.log
  best="$run/outputs/checkpoints/ckpt_best.pth"
  test -s "$best"
fi
export UP_FAIR_OUTPUT_ROOT="$run/eval"
# Reproduce the training recipe's original checkpoint selection and validation metrics.
python -m up train --evaluate --ng "$devices" --launch pytorch --config "$cfg" --opts runtime.platform "$PLATFORM" \
  saver.auto_resume false saver.resume_model "$best" \
  saver.save_dir "$run/eval/checkpoints" saver.results_dir "$run/eval/results" 2>&1 | tee eval.log
if [[ $task == yolo26-det && $PLATFORM == nvidia ]]; then
  python "$verify/verification/score_coco.py" --annotations "$COCO_ROOT/annotations/instances_val2017.json" \
    --predictions "$run/eval/results/predictions.json" | tee offline-ap.log
fi
