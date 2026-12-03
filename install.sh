#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
platform=${1:-nvidia}
case "$platform" in
  nvidia) python -m pip install -r requirements/nvidia.txt ;;
  metax_cuda) python -m pip install --no-index -r requirements/metax_cuda.txt ;;
  *) echo "Usage: bash install.sh {nvidia|metax_cuda}" >&2; exit 2 ;;
esac
pins=$(mktemp)
trap 'rm -f "$pins"' EXIT
python -c 'from importlib.metadata import version; print("torch==" + version("torch")); print("torchvision==" + version("torchvision"))' > "$pins"
python -m pip install -c "$pins" -r requirements.txt
(cd vendor/UP-MultiVendor && UP_BUILD_PLATFORM="$platform" MAX_JOBS="${MAX_JOBS:-2}" python setup.py build_ext --inplace)
