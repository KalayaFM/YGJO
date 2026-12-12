#!/usr/bin/env bash
# Linux x86_64. Needs uv, curl, tar, EGL, ffmpeg and a supported NVIDIA driver.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 027
export XDG_CACHE_HOME="$PWD/.cache" UV_CACHE_DIR="$PWD/.cache/uv"
mkdir -p deps assets/pi05_libero_base
uv_bin=${UV_BIN:-uv}
if [[ ! -e .policy/bin/python ]]; then "$uv_bin" venv .policy --python 3.12; fi
if [[ ! -e .sim/bin/python ]]; then "$uv_bin" venv .sim --python 3.10; fi
"$uv_bin" pip install --python .policy/bin/python --index https://download.pytorch.org/whl/cu128 \
    --index-strategy unsafe-best-match -r environment/policy.txt
"$uv_bin" pip install --python .sim/bin/python -r environment/sim.txt
for env in .sim .policy; do "$uv_bin" pip check --python "$env/bin/python"; done

download() {
  local url="$1" output="$2" sha="$3"
  if [[ ! -s "$output" ]]; then
    curl --fail --location --retry 5 --retry-all-errors --connect-timeout 20 --continue-at - -o "$output.part" "$url"
    echo "$sha  $output.part" | sha256sum -c -
    mv "$output.part" "$output"
  fi
  echo "$sha  $output" | sha256sum -c -
}
source_tree() {
  local repo="$1" rev="$2" sha="$3" name="${1##*/}"
  download "https://codeload.github.com/$repo/tar.gz/$rev" "deps/$name.tar.gz" "$sha"
  if [[ ! -d "deps/$name" ]]; then
    mkdir "deps/$name"
    tar -xzf "deps/$name.tar.gz" --strip-components=1 -C "deps/$name"
  fi
  # Verify the source files used by this experiment against the pinned archive.
  python3 - "$name" <<'PY'
from pathlib import Path
import sys, tarfile
base = Path("deps")/sys.argv[1]
with tarfile.open(str(base) + ".tar.gz") as archive:
    for item in archive:
        if item.isfile() and item.name.endswith((".py", ".bddl", ".pruned_init", ".xml")):
            path = base / item.name.split("/", 1)[1]
            if path.read_bytes() != archive.extractfile(item).read():
                raise RuntimeError(f"source differs from pinned version: {path}")
PY
}
source_tree yuffish/VLA-CF 8280a500a01f7f7d45efe202cb416ca362aa8c1a ace5d4b819c216d9809e89e8f658ad552c0aff8cbd932eb52d9cc06a373f8ce3
source_tree zhangy0822/CofactVLA 7cbae824f2c55a154340cbf4b52b9125452e124d 5d6b7e0a6ce05010c9cb7749fc1130242c2b31ab084f443ce02b42fc78f8c57d
repo="${HF_ENDPOINT:-https://huggingface.co}/lerobot/pi05_libero_base/resolve/5fcf06fc42b6717e22ab885fd381a096574b12c7"
download "$repo/config.json" assets/pi05_libero_base/config.json 4d59e79adda2b1467e00f4c76390d95bfe05e9f1eff5f4da08aa493d6fe08651
download "$repo/model.safetensors" assets/pi05_libero_base/model.safetensors 21b8711787c4a75861b02cff6aa81675a3a943d32b435a68262ac4461e476ba4
download https://storage.googleapis.com/big_vision/paligemma_tokenizer.model assets/paligemma_tokenizer.model 8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6
download https://storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json assets/norm_stats.json b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84
