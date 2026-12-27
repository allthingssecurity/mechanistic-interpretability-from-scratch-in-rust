#!/bin/sh
# Fetch the language model (1.2 GB) into the folder `model`, and check that it arrived whole.
set -e
cd "$(dirname "$0")"
from=${1:-https://huggingface.co/Qwen/Qwen3-0.6B-Base/resolve/da87bfb608c14b7cf20ba1ce41287e8de496c0cd}
mkdir -p model
for file in tokenizer.json model.safetensors; do
  echo "$file"
  # If an earlier try was cut off, go on from there.
  [ -f "model/$file" ] || { curl -fL -C - -o "model/$file.part" "$from/$file"; mv "model/$file.part" "model/$file"; }
done
cd model
if command -v shasum > /dev/null; then check="shasum -a 256 -c"; else check="sha256sum -c"; fi
$check <<'SUMS'
c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539  tokenizer.json
cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba  model.safetensors
SUMS
