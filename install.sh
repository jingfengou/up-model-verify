#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
platform=${1:-nvidia}
export PLATFORM="$platform"
if [[ "$platform" == nvidia ]]; then
  python -m pip install -r requirements/nvidia.txt
fi
pins=$(mktemp)
trap 'rm -f "$pins"' EXIT
python -c 'from importlib.metadata import version; print("torch==" + version("torch")); print("torchvision==" + version("torchvision"))' > "$pins"
python -m pip install -c "$pins" -r requirements.txt
UP_BUILD_PLATFORM=auto MAX_JOBS="${MAX_JOBS:-2}" python -m pip install --no-build-isolation --no-deps -e vendor/UP-MultiVendor
