#!/usr/bin/env bash
# Build the patched llama.cpp and download the model. Safe to run again: finished steps are skipped.
#   ./install.sh               everything
#   ./install.sh --abliterate  also build the optional rank-1 abliteration LoRA (abliteration-r1.gguf)
#   ./install.sh --build-only  no model download
# env: MODELS=<folder for the two model files>  JOBS=<build jobs>  NVCC=<path to nvcc>  ABLITERATE=1
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"; . ./versions.env
MODELS=${MODELS:-$PWD/models}; JOBS=${JOBS:-$(( $(nproc) > 8 ? 8 : $(nproc) ))}
BUILD_ONLY=0; ABLITERATE=${ABLITERATE:-0}
for arg in "$@"; do
  case "$arg" in
    --build-only) BUILD_ONLY=1 ;;
    --abliterate) ABLITERATE=1 ;;
    *) echo "unknown option: $arg" >&2; exit 1 ;;
  esac
done
die() { echo "error: $*" >&2; exit 1; }

for c in git cmake curl sha256sum c++ nvidia-smi; do command -v "$c" >/dev/null || die "'$c' is missing, install it first"; done
NVCC=${NVCC:-$(command -v nvcc || ls /opt/cuda/bin/nvcc /usr/local/cuda/bin/nvcc 2>/dev/null | head -1 || true)}
[[ -x $NVCC ]] || die "nvcc not found: install the CUDA toolkit, or set NVCC=/path/to/nvcc"
IFS=', ' read -r cap mem < <(nvidia-smi --query-gpu=compute_cap,memory.total --format=csv,noheader,nounits | head -1)
arch=${cap/./}
(( arch >= 80 )) || die "this GPU is compute capability $cap; the kernels need 8.0 or newer (RTX 30 series and up)"
(( arch == 86 )) || echo "note: only tested on compute capability 8.6 (RTX 3090), yours is $cap"
(( mem >= 23000 )) || echo "warning: the GPU has $mem MiB, the model needs about 19 to 20 GB. It will probably not fit."

if [[ ! -d llama.cpp/.git ]]; then
  echo "== fetching llama.cpp ${LLAMA_COMMIT:0:9}"
  rm -rf llama.cpp.tmp; git init -q llama.cpp.tmp
  git -C llama.cpp.tmp fetch -q --depth 1 "$LLAMA_REPO" "$LLAMA_COMMIT"
  git -C llama.cpp.tmp -c advice.detachedHead=false -c core.autocrlf=false checkout -q FETCH_HEAD
  mv llama.cpp.tmp llama.cpp
fi
sum=$(cat patches/glimmer-turbo.patch patches/glimmer-w8-attn.patch patches/glimmer-mask-free-attn.patch patches/glimmer-chat-cache.patch patches/glimmer-multi-slot.patch patches/glimmer-prompt-bits.patch | sha256sum | cut -d' ' -f1)
if [[ $(cat llama.cpp/.glimmer-turbo 2>/dev/null) != "$sum" ]]; then
  echo "== applying the patches"
  git -C llama.cpp reset -q --hard "$LLAMA_COMMIT"; git -C llama.cpp clean -fdq -e build
  git -C llama.cpp apply --whitespace=nowarn ../patches/glimmer-turbo.patch
  git -C llama.cpp apply --whitespace=nowarn ../patches/glimmer-w8-attn.patch
  git -C llama.cpp apply --whitespace=nowarn ../patches/glimmer-mask-free-attn.patch
  git -C llama.cpp apply --whitespace=nowarn ../patches/glimmer-chat-cache.patch
  git -C llama.cpp apply --whitespace=nowarn ../patches/glimmer-multi-slot.patch
  git -C llama.cpp apply --whitespace=nowarn ../patches/glimmer-prompt-bits.patch
  echo "$sum" > llama.cpp/.glimmer-turbo
fi
echo "== building with $JOBS jobs (the CUDA kernels take 5 to 20 minutes the first time)"
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$arch" -DCMAKE_CUDA_COMPILER="$NVCC" > build.log 2>&1 || { tail -20 build.log; die "configure failed, see build.log"; }
cmake --build llama.cpp/build -j "$JOBS" --target llama-server >> build.log 2>&1 || { grep -iE 'error' build.log | tail -20; die "build failed, see build.log"; }

get() { # <file> <sha256> [url]
  local url=${3:-$HF_BASE/$1}
  if [[ ! -f $MODELS/$1 ]]; then
    echo "== downloading $1"
    curl -fL --retry 5 -C - -o "$MODELS/$1.part" "$url"
    echo "== checking $1"; echo "$2  $MODELS/$1.part" | sha256sum -c --quiet || die "$1.part is damaged, delete it and run this again"
    mv "$MODELS/$1.part" "$MODELS/$1"
  fi
}
if (( BUILD_ONLY == 0 )); then
  mkdir -p "$MODELS"; echo "== model files in $MODELS (17.6 GB; license and usage policy: huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)"
  get "$TARGET" "$TARGET_SHA"; get "$DRAFT" "$DRAFT_SHA"
  if (( ABLITERATE != 0 )) && [[ ! -f $MODELS/$LORA_FILE ]]; then
    get "$EDIT_FILE" "$EDIT_SHA" "$EDIT_URL"
    command -v python3 >/dev/null || die "python3 is required for --abliterate"
    python3 -c "import numpy" 2>/dev/null || die "numpy is required for --abliterate (pip install numpy), or download prebuilt $LORA_FILE from huggingface.co/avinist/Muse-Glimmer-1.5-30B-abliterated-glimmer-turbo-lora"
    echo "== generating rank-1 abliteration LoRA: $MODELS/$LORA_FILE"
    python3 tools/make_abliteration_lora.py --gguf "$MODELS/$TARGET" --edit "$MODELS/$EDIT_FILE" --out "$MODELS/$LORA_FILE"
  fi
fi
echo "done. Start it with ./run.sh"
